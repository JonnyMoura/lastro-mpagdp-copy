'''
/ai/rag/answerJobs.py
-> background queue for RAG answers, and the JSON shape the frontend renders

A local model answer takes minutes, longer than any HTTP request should stay
open (nginx, browsers and phones cut it). So the frontend submits a question,
gets a job id at once, and polls until the answer is ready. Jobs live in
memory only: the frontend keeps its session in memory too, so a page refresh
ends both. This relies on gunicorn running a single worker process.
'''

import logging
import os
import re
import secrets
import threading
import time
from collections import OrderedDict, deque

from ai.llm import claude
from ai.rag.ragQuery import (
    ModelBusyError, NO_CONTEXT_ANSWER, _ANSWER_LINK_RE, _video_key,
    answerExplorationQuestion, extract_answer_videos, get_cached_answer,
    clean_answer_text,
)

logger = logging.getLogger(__name__)

ANSWER_QUEUE_MAX = int(os.getenv('ANSWER_QUEUE_MAX', '20' if claude.using_claude() else '5'))            # waiting, not counting the running one
ANSWER_JOB_TTL_SECONDS = int(os.getenv('ANSWER_JOB_TTL_SECONDS', '7200'))
ANSWER_JOBS_MAX = 500
MAX_FOLLOW_UPS = 4


class QueueFullError(RuntimeError):
    pass


# ==================================================
# answer text -> frontend payload
# ==================================================

_PARAGRAPH_SPLIT_RE = re.compile(r'\n\s*\n')
_SENTENCE_END_RE = re.compile(r'[.!?…]["”»)]?\s+')
_EMPHASIS_RE = re.compile(r'\*\*|__')
_BARE_URL_RE = re.compile(r'\s*\(?https?://[^\s)]+\)?')


def _split_follow_up(paragraphs):
    """The prompt ends the answer with one follow-up question, either as its
    own paragraph or as the last sentence of the last one. Returns
    (paragraphs without it, question or None)."""
    if not paragraphs:
        return paragraphs, None
    last = paragraphs[-1].rstrip()
    if not last.endswith('?'):
        return paragraphs, None

    # Start of the last sentence: after the last sentence end before the '?'.
    # A short fragment means a false end such as "S. Jorge"; extend it back.
    starts = [m.end() for m in _SENTENCE_END_RE.finditer(last[:-1])]
    start = 0
    for candidate in reversed(starts):
        if len(last) - candidate >= 25:
            start = candidate
            break
    question = last[start:].strip()
    rest = last[:start].strip()
    remaining = paragraphs[:-1] + ([rest] if rest else [])
    return remaining, question


def _strip_links(paragraph, video_index):
    """Markdown -> plain text plus the exact position of every cited video, so
    the frontend links the right video even when several share a title
    ("Chamarrita" alone belongs to at least four artists)."""
    paragraph = _EMPHASIS_RE.sub('', paragraph)
    text_parts, links, cursor, length = [], [], 0, 0
    for match in _ANSWER_LINK_RE.finditer(paragraph):
        before = paragraph[cursor:match.start()]
        text_parts.append(before)
        length += len(before)
        title = match.group(1)
        video = video_index.get(_video_key(match.group(2)))
        if video:
            links.append({'start': length, 'end': length + len(title), 'videoId': str(video['id'])})
        text_parts.append(title)
        length += len(title)
        cursor = match.end()
    text_parts.append(paragraph[cursor:])
    return {'text': ''.join(text_parts).strip(), 'links': links}


def _first_part(value):
    return re.split(r'[,\n]', value or '', maxsplit=1)[0].strip()


def _frontend_video(video):
    """Backend video dict -> the frontend's AnswerVideo shape."""
    place = _first_part(video.get('location'))
    municipality = (video.get('municipality') or '').strip()
    where = ', '.join(dict.fromkeys(p for p in (place, municipality) if p))
    year = (video.get('date') or '')[:4]
    places = list(dict.fromkeys(
        p for p in (municipality, (video.get('region') or '').strip()) if p
    ))
    categories = video.get('categories') or []
    return {
        'id': str(video['id']),
        'title': video.get('title') or '',
        'author': video.get('artist') or '',
        'category': categories[0] if categories else '',
        'categories': categories,
        'info': ' · '.join(p for p in (where, year) if p),
        'places': places,
        'link': video.get('link'),
        'embedUrl': video.get('embed_url'),
        'citedAs': video.get('cited_as'),
    }


def _follow_ups(model_question, videos):
    """The model's own question first, then a few built from what was cited."""
    follow_ups = [model_question] if model_question else []
    authors = [v['author'] for v in videos if v['author']]
    places = [p for v in videos for p in v['places']]
    categories = [v['category'] for v in videos if v['category']]
    if authors:
        follow_ups.append(f"Que outros vídeos há de {authors[0]}?")
    if places:
        follow_ups.append(f"Que outros artistas foram gravados em {places[0]}?")
    if categories:
        top = max(dict.fromkeys(categories), key=categories.count)
        follow_ups.append(f"Que mais há na categoria {top}?")
    return list(dict.fromkeys(follow_ups))[:MAX_FOLLOW_UPS]


def build_answer_payload(question, answer, artist_relationships):
    """
    {question, paragraphs: [{text, links: [{start, end, videoId}]}],
     videos: [AnswerVideo...], followUps: [str...], answerText: str}
    answerText is the plain answer, which the frontend sends back as history.
    """
    from ai.rag.ragQuery import _video_index

    if not answer or answer == NO_CONTEXT_ANSWER:
        return {'question': question, 'paragraphs': [{'text': answer or NO_CONTEXT_ANSWER, 'links': []}],
                'videos': [], 'followUps': [], 'answerText': answer or NO_CONTEXT_ANSWER}

    answer = clean_answer_text(answer)  # also covers answers cached before the fix
    raw = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(answer.strip()) if p.strip()]
    raw, model_question = _split_follow_up(raw)
    if model_question:
        # The follow-up is a button label: titles only, never "[Title](url)" or a URL.
        model_question = _BARE_URL_RE.sub('', _strip_links(model_question, {})['text']).strip()

    index = _video_index(artist_relationships)
    paragraphs = [_strip_links(p, index) for p in raw]
    videos = [_frontend_video(v) for v in extract_answer_videos(answer, artist_relationships)]
    return {
        'question': question,
        'paragraphs': paragraphs,
        'videos': videos,
        'followUps': _follow_ups(model_question, videos),
        'answerText': '\n\n'.join(p['text'] for p in paragraphs),
    }


# ==================================================
# job queue
# ==================================================

_jobs = OrderedDict()          # id -> job dict
_queue = deque()               # ids waiting
_lock = threading.Condition()
_workers = []
# Answers written at the same time. A local model writes one at a time; the
# Claude API answers several visitors in parallel.
ANSWER_WORKERS = max(1, int(os.getenv('ANSWER_WORKERS', str(claude.DEFAULT_PARALLEL_ANSWERS))))


def _public(job):
    view = {
        'id': job['id'],
        'question': job['question'],
        'status': job['status'],
        'elapsedSeconds': int((job.get('finished') or time.time()) - job['created']),
        # history turns the model actually got (known once generation starts)
        'historyTurns': len(job.get('used_history') or []),
    }
    if job['status'] == 'queued':
        view['position'] = list(_queue).index(job['id']) + 1 if job['id'] in _queue else 1
    if job['status'] == 'done':
        view['result'] = job['result']
    if job['status'] == 'error':
        view['error'] = job['error']
    return view


def _prune(now):
    for job_id in list(_jobs):
        job = _jobs[job_id]
        expired = job.get('finished') and now - job['finished'] > ANSWER_JOB_TTL_SECONDS
        if expired or (len(_jobs) > ANSWER_JOBS_MAX and job['status'] in ('done', 'error')):
            del _jobs[job_id]


def _ensure_workers():
    _workers[:] = [w for w in _workers if w.is_alive()]
    while len(_workers) < ANSWER_WORKERS:
        worker = threading.Thread(target=_work, name=f'answer-worker-{len(_workers) + 1}', daemon=True)
        worker.start()
        _workers.append(worker)


def _waits_for_earlier(job):
    """True while an earlier question of the same session is still queued or
    being written: its answer is part of this job's history."""
    return any(
        _jobs.get(pid, {}).get('status') in ('queued', 'running')
        for pid in job.get('previous_ids') or []
    )


def _next_ready_job():
    """Oldest queued job whose session has no earlier question pending
    (call with _lock held). Other visitors' questions don't wait for it."""
    for job_id in list(_queue):
        job = _jobs.get(job_id)
        if job is None:
            _queue.remove(job_id)
            continue
        if not _waits_for_earlier(job):
            _queue.remove(job_id)
            return job
    return None


HISTORY_TURNS = 2


def _resolve_history(job):
    """
    The history the model gets, decided when generation starts. A session
    asks quickly ("Quem toca adufe?" then "E desses, quem e da Beira Baixa?")
    long before the first answer is written, so the history the frontend had
    at submit time can be empty. A job only starts once every earlier
    question of its session has finished (_next_ready_job), so rebuild the
    history from those jobs, falling back to what was sent.
    """
    with _lock:
        turns = [
            {'question': prev['question'], 'answer': prev['result']['answerText']}
            for prev in (_jobs.get(pid) for pid in job.get('previous_ids') or [])
            if prev and prev['status'] == 'done' and prev.get('result')
        ]
    return turns[-HISTORY_TURNS:] or job['history']


def _run(job):
    from ai.rag.setup import getRagState

    job['used_history'] = _resolve_history(job)

    # Development only: answer every question with a saved real answer after a
    # short delay, to work on the frontend without waiting for the model.
    fixture = os.getenv('DEV_ANSWER_FIXTURE')
    if fixture:
        time.sleep(float(os.getenv('DEV_ANSWER_FIXTURE_DELAY', '5')))
        with open(fixture, encoding='utf-8') as f:
            answer = f.read()
        return build_answer_payload(job['question'], answer, getRagState().artist_relationships)

    while True:
        try:
            answer = answerExplorationQuestion(job['model_question'], history=job['used_history'])
            return build_answer_payload(job['question'], answer, getRagState().artist_relationships)
        except ModelBusyError:
            # Only the debug page can hold the slot besides this worker.
            time.sleep(5)


def _work():
    while True:
        with _lock:
            job = _next_ready_job()
            while job is None:
                _lock.wait()
                job = _next_ready_job()
            job['status'] = 'running'
            job['started'] = time.time()
        try:
            result, error = _run(job), None
        except Exception as e:   # the model being down must not kill the worker
            logger.error('Answer job %s failed: %s', job['id'], e)
            result, error = None, 'O modelo esta indisponivel de momento. Tenta novamente mais tarde.'
        with _lock:
            job['finished'] = time.time()
            job['status'] = 'done' if error is None else 'error'
            job['result'], job['error'] = result, error
            _lock.notify_all()   # a follow-up of this session may be ready now


def submit(question, history=None, model_question=None, previous_ids=None):
    """Queues a question; returns the public job view. Raises QueueFullError.
    model_question, when given, is what the model sees (e.g. the question plus
    the project the user was looking at); 'question' is what the user typed.
    previous_ids are the session's earlier answer job ids, oldest first."""
    now = time.time()
    model_question = model_question or question
    job = {'id': secrets.token_urlsafe(8), 'question': question, 'model_question': model_question,
           'history': history, 'previous_ids': list(previous_ids or [])[-10:], 'status': 'queued', 'created': now, 'result': None, 'error': None}

    # Only trust the cache when no earlier question of the session is still
    # pending (otherwise the history to use isn't known yet).
    with _lock:
        earlier_pending = _waits_for_earlier(job)
    cached = None if earlier_pending else get_cached_answer(model_question, history)
    if cached is not None:
        job['used_history'] = history
        from ai.rag.setup import getRagState
        job.update(status='done', finished=now,
                   result=build_answer_payload(question, cached, getRagState().artist_relationships))
        with _lock:
            _prune(now)
            _jobs[job['id']] = job
            return _public(job)

    with _lock:
        _prune(now)
        if len(_queue) >= ANSWER_QUEUE_MAX:
            raise QueueFullError('queue full')
        _jobs[job['id']] = job
        _queue.append(job['id'])
        _ensure_workers()
        _lock.notify_all()
        return _public(job)


def status(job_id):
    """Public view of a job, or None if unknown or expired."""
    with _lock:
        job = _jobs.get(job_id)
        return _public(job) if job else None
