'''
/ai/rag/ragQuery.py
-> builds the exploration prompt from retrieved graph context and generates an answer
'''

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
import requests
from dotenv import load_dotenv

from ai.rag.retrieval import retrieve_exploration_context

load_dotenv()
logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv('QWEN_MODEL', 'qwen3.8:27b')
ANTHROPIC_MODEL = os.getenv('ANTHROPIC_MODEL', 'claude-sonnet-5')
OLLAMA_CHAT_URL = os.getenv('OLLAMA_CHAT_URL', 'http://localhost:11434/api/chat')
OLLAMA_NUM_CTX = int(os.getenv('OLLAMA_NUM_CTX', '16384'))
# 2-4 Portuguese paragraphs (~450 words) need ~700-900 tokens; leave headroom
OLLAMA_NUM_PREDICT = int(os.getenv('OLLAMA_NUM_PREDICT', '1200'))
OLLAMA_KEEP_ALIVE = os.getenv('OLLAMA_KEEP_ALIVE', '-1')
try:
    OLLAMA_KEEP_ALIVE = int(OLLAMA_KEEP_ALIVE)
except ValueError:
    pass
MAX_CONTEXT_CHARS = int(os.getenv('MAX_CONTEXT_CHARS', '32000'))
# a single block never takes more than this, so more distinct sources fit
MAX_BLOCK_CHARS = int(os.getenv('MAX_BLOCK_CHARS', '2600'))
ANSWER_CACHE_TTL_SECONDS = int(os.getenv('ANSWER_CACHE_TTL_SECONDS', '900'))
ANSWER_CACHE_MAX_ENTRIES = 128
PROMPT_VERSION = 'v5-attribution-verified-links'

# One local model generation at a time: a second request would only queue
# inside Ollama for many minutes while holding a server thread.
MAX_CONCURRENT_GENERATIONS = int(os.getenv('MAX_CONCURRENT_GENERATIONS', '1'))
GENERATION_QUEUE_WAIT_SECONDS = float(os.getenv('GENERATION_QUEUE_WAIT_SECONDS', '10'))
_generation_slots = threading.BoundedSemaphore(MAX_CONCURRENT_GENERATIONS)

_answer_cache = OrderedDict()
_answer_cache_lock = threading.Lock()

NO_CONTEXT_ANSWER = "Nao encontrei informacao relevante no arquivo para responder a essa pergunta."


class ModelBusyError(RuntimeError):
    """Raised when every generation slot is taken (route answers 503)."""


# ==================================================
# context fitting
# ==================================================

# Discovery blocks come out of retrieval grouped by mechanism (primary text,
# geographic, concept, cultural, semantic, ...). Cutting that string at a
# character position kept only the first few primary/geographic blocks and
# always dropped the semantic and lexical matches to the question itself.
# Blocks are therefore fitted whole, interleaving mechanisms by priority.
_DISCOVERY_PRIORITY = [
    'semantic', 'text_fallback', 'primary_text', 'cultural', 'disruptive',
    'concept', 'geographic', 'community_spotlight', 'community_namelist',
]
_LEADING_PRIMARY_BLOCKS = 2


def classify_discovery_block(block_text):
    """Maps a discovery block back to the retrieval mechanism that produced
    it, using each block's distinguishing marker (see retrieval.py)."""
    if '(mesma comunidade de' in block_text:
        return 'community_spotlight'
    if 'Outros artistas desta comunidade:' in block_text:
        return 'community_namelist'
    if '(categoria fora da musica:' in block_text:
        return 'disruptive'
    if '(correspondencia semantica)' in block_text:
        return 'semantic'
    if '(mesma regiao:' in block_text:
        return 'geographic'
    if 'Conceitos partilhados:' in block_text:
        return 'concept'
    if 'Temas culturais partilhados:' in block_text:
        return 'cultural'
    if block_text.startswith('  [Sobre '):
        return 'primary_text'
    return 'text_fallback'


def _cap_context(context, limit):
    context = context.strip()
    if len(context) <= limit:
        return context

    boundary = context.rfind('\n\n', 0, limit)
    if boundary < limit // 2:
        boundary = context.rfind('. ', 0, limit)
        if boundary >= limit // 2:
            boundary += 1
        else:
            boundary = limit
    return context[:boundary].rstrip()


def _cap_block(block, limit=None):
    limit = limit or MAX_BLOCK_CHARS
    block = block.strip('\n')
    if len(block) <= limit:
        return block
    return _cap_context(block, limit) + ' [...]'


def _pack_blocks(blocks, budget):
    """Adds whole blocks in order while they fit; a block that doesn't fit is
    skipped so a smaller, later block can still use the space."""
    selected, used = [], 0
    for block in blocks:
        cost = len(block) + (2 if selected else 0)
        if used + cost <= budget:
            selected.append(block)
            used += cost
    return selected


def _order_discoveries(discovery_blocks):
    queues = {kind: [] for kind in _DISCOVERY_PRIORITY}
    for block in discovery_blocks:
        queues.setdefault(classify_discovery_block(block), []).append(_cap_block(block))

    ordered = queues['primary_text'][:_LEADING_PRIMARY_BLOCKS]
    queues['primary_text'] = queues['primary_text'][_LEADING_PRIMARY_BLOCKS:]
    while any(queues.values()):
        for kind in _DISCOVERY_PRIORITY:
            if queues.get(kind):
                ordered.append(queues[kind].pop(0))
    return ordered


def fit_context_blocks(direct_blocks, discovery_blocks, community_summary=''):
    """Returns (direct, discovery, community) context strings within
    MAX_CONTEXT_CHARS, with budget unused by one section given to discovery."""
    direct_limit = int(MAX_CONTEXT_CHARS * 0.35)
    community_limit = int(MAX_CONTEXT_CHARS * 0.06)

    direct = _pack_blocks([_cap_block(b, 3200) for b in direct_blocks or []], direct_limit)
    community = _cap_context(community_summary or '', community_limit)
    direct_text = '\n\n'.join(direct)

    discovery_budget = max(0, MAX_CONTEXT_CHARS - len(direct_text) - len(community))
    discovery = _pack_blocks(_order_discoveries(discovery_blocks or []), discovery_budget)
    return direct_text, '\n\n'.join(discovery), community


def _fit_context(direct_context, discovery_context, community_context):
    """Safety cap for callers that pass pre-joined strings (diagnostic
    scripts). Unused direct/community budget goes to discovery."""
    direct_context = _cap_context(direct_context or '', int(MAX_CONTEXT_CHARS * 0.4))
    community_context = _cap_context(community_context or '', int(MAX_CONTEXT_CHARS * 0.08))
    discovery_limit = max(0, MAX_CONTEXT_CHARS - len(direct_context) - len(community_context))
    return direct_context, _cap_context(discovery_context or '', discovery_limit), community_context


def _format_history(history):
    turns = []
    for item in (history or [])[-2:]:
        if not isinstance(item, dict):
            continue
        question = item.get('question')
        answer = item.get('answer')
        if isinstance(question, str) and isinstance(answer, str):
            turns.append(f"Utilizador: {question[:500]}\nAssistente: {answer[:800]}")
    return '\n\n'.join(turns)


# ==================================================
# prompt
# ==================================================

def build_exploration_prompt(
    direct_context, discovery_context, community_context, question, history=None,
):
    direct_context, discovery_context, community_context = _fit_context(
        direct_context, discovery_context, community_context,
    )
    history_text = _format_history(history)
    history_section = (
        "**Conversa anterior (apenas para continuidade, nao como fonte factual):**\n"
        f"{history_text}\n\n"
        if history_text else ""
    )
    return f"""Es um especialista no arquivo da Musica Portuguesa a Gostar Dela Propria (MPAGDP), que documenta nao so musica mas tambem poesia, danca, artesanato, gastronomia, religiao, festas, historias de vida, paisagens sonoras, cultura cigana, medicina popular e muitas outras dimensoes da cultura popular portuguesa. Responde a pergunta do utilizador usando o contexto fornecido como unica fonte de factos, citacoes e links.

A resposta deve ter entre 2 e 4 paragrafos de prosa fluida, sem titulos, cabecalhos markdown, listas ou numeracao, e no total nao deve passar de cerca de 450 palavras. Ajusta o tamanho ao contexto: usa 2 paragrafos quando o material relevante for escasso ou a pergunta for simples; usa 3 ou 4 quando o contexto trouxer varios artistas, videos ou ligacoes culturais bem documentadas. Nao acrescentes paragrafos so para encher.

No primeiro paragrafo responde diretamente a pergunta com os factos mais relevantes do 'Contexto Direto' e do 'Contexto de Descobertas': artistas, instrumentos, regioes, categorias e videos. Sempre que mencionares um video cujo link esteja no contexto, refere o titulo exacto e o link no formato [Titulo exacto](link).

Se o contexto nao tiver nenhuma correspondencia explicita para a pergunta, diz isso numa unica frase curta no inicio do primeiro paragrafo e, logo a seguir, apresenta o material documentado mais proximo ou semelhante que exista no contexto: o mesmo tema visto de outro angulo, a mesma dimensao cultural (por exemplo outro doce, prato ou refeicao comunitaria para uma pergunta sobre gastronomia; historias de partida, exilio, saudade ou regresso para uma pergunta sobre emigracao), o mesmo instrumento, regiao, genero ou pratica. Explica em poucas palavras porque esse material e semelhante e inclui os links desses videos. Nunca respondas apenas que nao ha informacao enquanto houver no contexto material proximo que possas apresentar.

Nos paragrafos seguintes desenvolve ate tres ligacoes culturais documentadas no 'Contexto de Descobertas' que vao alem da musica: religiao e devocao popular, festas e celebracoes comunitarias, agricultura e vida rural, o ciclo do Natal, gastronomia tradicional, vida costeira e pesca, medicina popular, artesanato e oficios (incluindo a construcao de instrumentos), poesia e tradicao oral, cultura cigana e romani, historias de vida e emigracao, paisagens sonoras, danca, lendas e contos, rituais funebres e carnaval. Da preferencia a citacoes curtas das secoes "Transcricao do video" e "Descricao visual".

Apresenta uma semelhanca como semelhanca ("um tema proximo e...", "no mesmo espirito...") e nunca como se fosse a resposta exacta. Nao infiras factos a partir de uma regiao, instrumento, titulo ou identidade, e distingue o que esta documentado do que e interpretacao.

Termina o ultimo paragrafo com uma unica pergunta de seguimento em portugues que convide a explorar um dos temas ou videos mencionados.

**Regras:**
- Escreve em portugues, entre 2 e 4 paragrafos separados por uma linha em branco, sem cabecalhos ("#", "##"), listas ou numeracao.
- Cita links sempre no formato [Titulo exacto](link); nunca uses "->", parenteses depois do titulo ou um URL sem titulo.
- NUNCA inventes, adivinhes ou alteres informacao, citacoes ou links: so cites um link se ele aparecer literalmente no contexto.
- Usa um link apenas com o titulo que lhe esta associado no contexto ("Titulo -> link"); se um titulo aparece sem link, menciona-o sem link e nunca lhe atribuas o link de outro video.
- Atribui cada facto apenas ao artista ou video em cujo bloco ele aparece; nao transfiras locais, entidades, datas ou historias de um bloco para outro artista.
- Nao cries relacoes de causa e efeito entre acontecimentos (por exemplo "o que levou a", "culminou em") se o contexto nao as afirmar explicitamente.
- Escreve os nomes de artistas, lugares e videos exactamente como aparecem no contexto.
- So digas que o arquivo nao tem nada relacionado se o contexto estiver realmente vazio ou sem qualquer material proximo.

---
**Contexto Direto:**
{direct_context}

**Contexto de Descobertas:**
{discovery_context}

**Contexto de Comunidade:**
{community_context}
---

{history_section}**Pergunta:** {question}

**Resposta:**
"""


# ==================================================
# generation
# ==================================================

def _trim_to_last_sentence(text):
    """Used when generation hit num_predict: drop the cut-off sentence."""
    text = text.rstrip()
    match = list(re.finditer(r'[.!?»")\]](?=\s|$)', text))
    if match and match[-1].end() > len(text) // 2:
        return text[:match[-1].end()]
    return text


def generate_exploration_answer(prompt, provider='ollama', model_name=None):
    if provider == 'anthropic':
        import anthropic  # optional dependency, only for this provider

        selected_model = model_name or ANTHROPIC_MODEL
        try:
            response = anthropic.Anthropic().messages.create(
                model=selected_model,
                max_tokens=1800,
                messages=[{'role': 'user', 'content': prompt}],
            )
        except anthropic.APIError as e:
            raise RuntimeError(f"Anthropic answer generation failed: {e}") from e
        answer = next((block.text for block in response.content if block.type == 'text'), '')
        if not answer:
            raise RuntimeError("Anthropic returned no text content.")
        return answer

    if provider == 'ollama':
        selected_model = model_name or MODEL_NAME
        try:
            request_data = {
                'model': selected_model,
                'messages': [{'role': 'user', 'content': prompt}],
                'stream': True,
                'keep_alive': OLLAMA_KEEP_ALIVE,
                'options': {
                    'num_ctx': OLLAMA_NUM_CTX,
                    'num_predict': OLLAMA_NUM_PREDICT,
                },
            }
            if selected_model.lower().startswith(('qwen3.8', 'qwen3.6')):
                request_data['think'] = False

            answer_parts = []
            done_reason = None
            with requests.post(
                OLLAMA_CHAT_URL,
                json=request_data,
                stream=True,
                timeout=(10, int(os.getenv('OLLAMA_TIMEOUT_SECONDS', '900'))),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    if isinstance(line, bytes):
                        line = line.decode('utf-8')
                    chunk = json.loads(line)
                    if chunk.get('error'):
                        raise ValueError(chunk['error'])
                    content = chunk.get('message', {}).get('content')
                    if content:
                        answer_parts.append(content)
                    if chunk.get('done'):
                        done_reason = chunk.get('done_reason')

            answer = ''.join(answer_parts).strip()
            if not answer:
                raise ValueError("Ollama returned no message content.")
            if done_reason == 'length':
                logger.warning("Answer hit num_predict=%s; trimming cut-off sentence.", OLLAMA_NUM_PREDICT)
                answer = _trim_to_last_sentence(answer)
            return answer
        except (requests.RequestException, ValueError) as e:
            raise RuntimeError(f"Qwen answer generation failed: {e}") from e

    raise ValueError(f"Unsupported exploration model provider: {provider}")


def answer_question_with_exploration(
    question, artist_relationships, name_to_artists,
    community_hierarchy, text_token_index, artist_texts,
    chunk_vectors=None, chunk_meta=None, provider='ollama', model_name=None,
    history=None,
):
    retrieval_question = question
    previous_questions = [
        item.get('question', '')
        for item in (history or [])[-2:]
        if isinstance(item, dict) and isinstance(item.get('question'), str)
    ]
    if previous_questions:
        retrieval_question = '\n'.join(previous_questions + [question])

    ctx = retrieve_exploration_context(
        retrieval_question, artist_relationships, name_to_artists,
        community_hierarchy, text_token_index, artist_texts,
        chunk_vectors=chunk_vectors, chunk_meta=chunk_meta,
    )

    direct_context, discovery_context, community_context = fit_context_blocks(
        ctx.get('direct') or [], ctx.get('discoveries') or [], ctx.get('community_summary', ''),
    )

    if not direct_context and not discovery_context:
        return NO_CONTEXT_ANSWER

    prompt = build_exploration_prompt(
        direct_context, discovery_context, community_context, question, history=history,
    )

    if not _generation_slots.acquire(timeout=GENERATION_QUEUE_WAIT_SECONDS):
        raise ModelBusyError("All generation slots are busy.")
    try:
        answer = generate_exploration_answer(
            prompt,
            provider=provider,
            model_name=model_name,
        )
    finally:
        _generation_slots.release()
    return verify_answer_links(answer, prompt)


# Context lines that pair a title with its link: "    - Title -> url" (artist
# video lists) and "    Video: Title -> url" (semantic hits).
_CONTEXT_LINK_RE = re.compile(r'^\s*(?:-|Video:)\s+(.+?)\s+->\s+(https?://\S+)\s*$', re.M)
_ANSWER_LINK_RE = re.compile(r'\[([^\]]+)\]\((https?://[^)\s]+)\)')
_TITLE_STRIP = ' "\'“”«»'


def _norm_title(title):
    return re.sub(r'\s+', ' ', title.strip(_TITLE_STRIP)).casefold()


def verify_answer_links(answer, prompt):
    """
    Keeps a markdown link only when its URL is in the context AND is paired
    there with that title. Otherwise the text stays and the link is dropped.
    The model sometimes reused a neighbouring link for a title that was
    listed without one (an artist with 27 videos lists every title but only
    10 links): the URL was real, so the 'invented link' check passed, but it
    opened a different video. Dropping (not re-titling) keeps the sentence
    consistent with what the model wrote.
    """
    titles_by_link = {}
    for title, link in _CONTEXT_LINK_RE.findall(prompt):
        titles_by_link.setdefault(link.rstrip('.,;'), set()).add(_norm_title(title))

    def _check(match):
        title, link = match.group(1), match.group(2)
        if _norm_title(title) in titles_by_link.get(link, ()):
            return match.group(0)
        logger.info('Dropped mismatched link in answer: %r -> %s', title, link)
        return title

    return strip_broken_links(_ANSWER_LINK_RE.sub(_check, answer))


# "[Adufe](link)" (a placeholder instead of a URL) and a bare "[Title]": both
# seen in Qwen answers once there were many titles without links in context.
_PLACEHOLDER_LINK_RE = re.compile(r'\[([^\]]+)\]\((?!https?://)[^)]*\)')
_BARE_BRACKETS_RE = re.compile(r'\[([^\]]+)\](?!\()')


def strip_broken_links(answer):
    """Keeps the text of a link that has no real URL, so the reader never sees
    markdown brackets. Real links "[Title](https://...)" are left alone."""
    answer = _PLACEHOLDER_LINK_RE.sub(r'\1', answer or '')
    return _BARE_BRACKETS_RE.sub(r'\1', answer)


# ==================================================
# public entry point + answer cache
# ==================================================

def _answer_cache_key(question, history):
    payload = json.dumps({
        'question': question,
        'history': history or [],
        'model': MODEL_NAME,
        'prompt': PROMPT_VERSION,
    }, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def get_cached_answer(question, history=None):
    """The cached answer for this question + history, or None. Lets the job
    queue finish a repeated question at once instead of queuing it."""
    cache_key = _answer_cache_key(question, history)
    with _answer_cache_lock:
        cached = _answer_cache.get(cache_key)
        if cached and time.monotonic() - cached[0] < ANSWER_CACHE_TTL_SECONDS:
            return cached[1]
    return None


def clear_answer_cache():
    """Called after the RAG state is rebuilt so stale answers aren't served."""
    with _answer_cache_lock:
        _answer_cache.clear()


# ==================================================
# structured video list for the frontend
# ==================================================

_VIMEO_ID_RE = re.compile(r'vimeo\.com/(?:video/)?(\d+)')
_video_index_cache = (None, {})   # (id(artist_relationships), {key: video})


def _video_key(link):
    match = _VIMEO_ID_RE.search(link or '')
    return match.group(1) if match else (link or '').strip()


def _first(values):
    return values[0] if values else ''


def _video_index(artist_relationships):
    """link/vimeo id -> card dict, built once per RAG state (rebuildRag
    swaps the dict, which invalidates this)."""
    global _video_index_cache
    if _video_index_cache[0] == id(artist_relationships):
        return _video_index_cache[1]
    index = {}
    for artist, entry in artist_relationships.items():
        for v in entry.get('videos', []):
            link = v.get('link')
            if not link:
                continue
            vimeo_id = _VIMEO_ID_RE.search(link)
            index[_video_key(link)] = {
                'id': v.get('index'),
                'title': v.get('theme') or '',
                'artist': artist,
                'link': link,
                'vimeo_id': vimeo_id.group(1) if vimeo_id else None,
                'embed_url': f"https://player.vimeo.com/video/{vimeo_id.group(1)}" if vimeo_id else None,
                'date': _first(v.get('dates', [])),
                'location': _first(v.get('locations', [])),
                'municipality': _first(v.get('municipalities', [])),
                'district': _first(v.get('districts', [])),
                'region': _first(v.get('regions', [])),
                'categories': list(v.get('categories', [])),
                'instruments': list(v.get('instruments', [])),
            }
    _video_index_cache = (id(artist_relationships), index)
    return index


def extract_answer_videos(answer, artist_relationships):
    """
    The videos cited in the final answer (after verify_answer_links), in
    order of first mention, one entry per video, as JSON-ready dicts so the
    frontend can render cards/embeds instead of parsing markdown. 'cited_as'
    is the link text used in the answer, to match a card to its mention.
    """
    index = _video_index(artist_relationships)
    videos, seen = [], set()
    for cited_as, link in _ANSWER_LINK_RE.findall(answer or ''):
        key = _video_key(link)
        if key in seen or key not in index:
            continue
        seen.add(key)
        videos.append({**index[key], 'cited_as': cited_as})
    return videos


def answerExplorationQuestionWithVideos(question, history=None):
    """Like answerExplorationQuestion, but returns
    {'answer': markdown text, 'videos': [video dicts cited in it]}."""
    from ai.rag.setup import getRagState

    answer = answerExplorationQuestion(question, history=history)
    return {
        'answer': answer,
        'videos': extract_answer_videos(answer, getRagState().artist_relationships),
    }


def answerExplorationQuestion(question, history=None):
    """
    Public entry point used by the Flask route: pulls the cached graph state
    built by ai.rag.setup.initRag/rebuildRag and answers the question.
    Raises ModelBusyError / RuntimeError when the model can't answer.
    """
    from ai.rag.setup import getRagState

    cache_key = _answer_cache_key(question, history)
    now = time.monotonic()
    with _answer_cache_lock:
        cached = _answer_cache.get(cache_key)
        if cached and now - cached[0] < ANSWER_CACHE_TTL_SECONDS:
            _answer_cache.move_to_end(cache_key)
            return cached[1]
        if cached:
            del _answer_cache[cache_key]

    state = getRagState()
    answer = answer_question_with_exploration(
        question,
        state.artist_relationships,
        state.name_to_artists,
        state.community_hierarchy,
        state.text_token_index,
        state.artist_texts,
        chunk_vectors=state.chunk_vectors,
        chunk_meta=state.chunk_meta,
        history=history,
    )
    if ANSWER_CACHE_TTL_SECONDS > 0 and answer != NO_CONTEXT_ANSWER:
        with _answer_cache_lock:
            _answer_cache[cache_key] = (time.monotonic(), answer)
            _answer_cache.move_to_end(cache_key)
            while len(_answer_cache) > ANSWER_CACHE_MAX_ENTRIES:
                _answer_cache.popitem(last=False)
    return answer
