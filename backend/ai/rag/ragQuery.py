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

from ai.llm import claude
from ai.rag.retrieval import retrieve_exploration_context

load_dotenv()
logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv('QWEN_MODEL', 'qwen3.8:27b')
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
PROMPT_VERSION = 'v11-no-archive-voice'

# Local model: one generation at a time (a second request would only queue
# inside Ollama for many minutes while holding a server thread). Claude API:
# several at once.
MAX_CONCURRENT_GENERATIONS = int(os.getenv(
    'MAX_CONCURRENT_GENERATIONS', str(claude.DEFAULT_PARALLEL_ANSWERS)))
# 2-4 paragraphs need ~700-900 tokens; adaptive thinking (if any) counts too
ANTHROPIC_MAX_TOKENS = int(os.getenv('ANTHROPIC_MAX_TOKENS', '4096'))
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
    return f"""Es um conhecedor da cultura popular portuguesa: musica, poesia, danca, artesanato, gastronomia, religiao, festas, historias de vida, paisagens sonoras, cultura cigana, medicina popular e muitas outras dimensoes. Guias o leitor pelas pessoas, lugares e tradicoes que aparecem nos videos da Musica Portuguesa a Gostar Dela Propria. Responde a pergunta do utilizador usando o contexto fornecido como unica fonte de factos, citacoes e links.

A resposta deve ter entre 2 e 4 paragrafos de prosa fluida, sem titulos, cabecalhos markdown, listas ou numeracao, com cerca de 300 a 450 palavras no total. Usa 2 paragrafos so quando o material relevante for mesmo escasso; normalmente usa 3 ou 4.

Escreve como um guia que convida a descobrir pessoas, lugares e tradicoes, nao como uma ficha tecnica nem como quem descreve uma colecao. Abre cada paragrafo com uma frase que enquadra o tema (o que aquele instrumento, pratica, lugar ou tradicao representa na cultura popular), apresenta depois os artistas e videos, e explica o que os liga entre si e porque vale a pena ve-los. Cita entre 5 e 10 videos, os mais significativos, e da-lhes espaco: o que revelam sobre a tradicao, que memoria, gesto ou significado carregam e como se ligam a outras praticas. Prefere essa reflexao a enumerar muitos nomes, datas, roupas e cenarios; usa um detalhe visual so quando ele diz algo sobre a tradicao. As frases de enquadramento podem ser gerais, mas nao podem acrescentar factos sobre artistas ou videos que nao estejam no contexto.

No primeiro paragrafo responde diretamente a pergunta com os factos mais relevantes do 'Contexto Direto' e do 'Contexto de Descobertas': artistas, instrumentos, regioes, categorias e videos. Sempre que mencionares um video cujo link esteja no contexto, refere o titulo exacto e o link no formato [Titulo exacto](link).

Se o contexto nao tiver material exactamente sobre o que foi perguntado, nao o digas: nunca escrevas que o arquivo nao tem, nao contem, nao regista ou nao documenta algo, nem que nao ha informacao ou correspondencia. Em vez disso, comeca pelo tema mais amplo que liga a pergunta ao material que existe e apresenta logo esse material, com os links dos videos: a mesma dimensao cultural (por exemplo a docaria tradicional, outros doces, pratos ou refeicoes comunitarias para uma pergunta sobre um doce ou prato; historias de partida, exilio, saudade ou regresso para uma pergunta sobre emigracao), o mesmo tema visto de outro angulo, o mesmo instrumento, regiao, genero ou pratica. Por exemplo, para um doce que nao aparece no contexto, comeca com algo como "Na docaria tradicional portuguesa, ..." e fala dos doces que estao documentados. Tambem nao uses formulas como "Embora X nao seja o foco dos registos disponiveis, ..." ou "nao ha um video dedicado a X, mas ...": comeca logo pelo que existe.

Nos paragrafos seguintes afasta-te progressivamente da pergunta e desenvolve ate tres ligacoes culturais documentadas no 'Contexto de Descobertas', incluindo ligacoes inesperadas, desde que estejam no contexto. Pelo menos um paragrafo deve levar o leitor para uma dimensao alem da musica: religiao e devocao popular, festas e celebracoes comunitarias, agricultura e vida rural, o ciclo do Natal, gastronomia tradicional, vida costeira e pesca, medicina popular, artesanato e oficios (incluindo a construcao de instrumentos), poesia e tradicao oral, cultura cigana e romani, historias de vida e emigracao, paisagens sonoras, danca, lendas e contos, rituais funebres e carnaval. Da preferencia a citacoes curtas das secoes "Transcricao do video" e "Descricao visual". Liga cada paragrafo ao anterior com uma transicao natural, para que a resposta se leia como um percurso.

Apresenta o que e proximo como proximo ("na mesma tradicao...", "no mesmo espirito...") e nunca como se fosse exactamente aquilo que foi perguntado. Nao infiras factos a partir de uma regiao, instrumento, titulo ou identidade, e distingue o que esta documentado do que e interpretacao.

Termina o ultimo paragrafo com uma unica pergunta de seguimento em portugues que convide a explorar um dos temas ou videos mencionados.

**Regras:**
- Escreve em portugues europeu, entre 2 e 4 paragrafos separados por uma linha em branco, sem cabecalhos ("#", "##"), listas ou numeracao.
- Trata o leitor sempre de forma cortes, sem "tu": "Quer...", "Gostaria de...", "lhe"; nunca "queres", "preferes", "gostavas", "te" ou "teu".
- Cita links sempre no formato [Titulo exacto](link); nunca uses "->", parenteses depois do titulo ou um URL sem titulo.
- NUNCA inventes, adivinhes ou alteres informacao, citacoes ou links: so cites um link se ele aparecer literalmente no contexto.
- Usa um link apenas com o titulo que lhe esta associado no contexto ("Titulo -> link"); se um titulo aparece sem link, menciona-o sem link e nunca lhe atribuas o link de outro video.
- Atribui cada facto apenas ao artista ou video em cujo bloco ele aparece; nao transfiras locais, entidades, datas ou historias de um bloco para outro artista.
- Nao cries relacoes de causa e efeito entre acontecimentos (por exemplo "o que levou a", "culminou em") se o contexto nao as afirmar explicitamente.
- Escreve os nomes de artistas, lugares e videos exactamente como aparecem no contexto.
- Fala diretamente dos artistas, videos, lugares e tradicoes. Nunca menciones o "contexto", a "informacao fornecida", "registos", "blocos", a base de dados, o sistema ou a ti proprio, e nunca digas o que falta.
- Nunca facas do arquivo, da colecao, do projeto ou da MPAGDP o assunto da frase: nada de "o arquivo mostra", "no arquivo", "o arquivo guarda", "e aqui que o arquivo nos leva" ou "o arquivo documenta". Em vez de "O arquivo mostra a gaita em Miranda do Douro", escreve "Em Miranda do Douro, a gaita de foles...".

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


def _answer_model(provider=None):
    provider = provider or claude.LLM_PROVIDER
    return claude.ANTHROPIC_MODEL if provider == 'anthropic' else MODEL_NAME


def generate_exploration_answer(prompt, provider=None, model_name=None):
    provider = provider or claude.LLM_PROVIDER
    if provider == 'anthropic':
        answer, stop_reason = claude.complete(
            prompt, max_tokens=ANTHROPIC_MAX_TOKENS, model=model_name, purpose='answer',
        )
        if stop_reason == 'max_tokens':
            logger.warning("Answer hit max_tokens=%s; trimming cut-off sentence.", ANTHROPIC_MAX_TOKENS)
            answer = _trim_to_last_sentence(answer)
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
    chunk_vectors=None, chunk_meta=None, provider=None, model_name=None,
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

    return clean_answer_text(_ANSWER_LINK_RE.sub(_check, normalize_link_forms(answer)))


# "[Adufe](link)" (a placeholder instead of a URL) and a bare "[Title]": both
# seen in Qwen answers once there were many titles without links in context.
_PLACEHOLDER_LINK_RE = re.compile(r'\[([^\]]+)\]\((?!https?://)[^)]*\)')
_BARE_BRACKETS_RE = re.compile(r'\[([^\]]+)\](?!\()')


# Claude sometimes writes a link in a non-markdown form:
#   '"Fonte do Salgueirinho" (https://vimeo.com/34174588)'
#   '"Português Emigrante" ([Português Emigrante](https://vimeo.com/1009621475))'
# Both become '[Title](url)' BEFORE verification, so the repaired link is
# still checked against the title the context pairs with that URL.
_QUOTED_DUP_LINK_RE = re.compile(r'["“«]([^"”»\n]{2,150})["”»]\s*\(\s*\[\1\]\((https?://[^)\s]+)\)\s*\)')
_QUOTED_BARE_URL_RE = re.compile(r'["“«]([^"”»\n]{2,150})["”»]\s*\((https?://[^)\s]+)\)')
# any URL in parentheses that is not a markdown link target
_BARE_PAREN_URL_RE = re.compile(r'(?<!\])\s*\(\s*https?://[^)\s]+\s*\)')


def normalize_link_forms(answer):
    answer = _QUOTED_DUP_LINK_RE.sub(r'[\1](\2)', answer or '')
    return _QUOTED_BARE_URL_RE.sub(r'[\1](\2)', answer)


def strip_broken_links(answer):
    """Keeps the text of a link that has no real URL, so the reader never sees
    markdown brackets or a raw URL. Real links "[Title](https://...)" are left
    alone."""
    answer = _PLACEHOLDER_LINK_RE.sub(r'\1', answer or '')
    answer = _BARE_BRACKETS_RE.sub(r'\1', answer)
    return _BARE_PAREN_URL_RE.sub('', answer)


# --------------------------------------------------
# statements about the system itself
# --------------------------------------------------
# The prompt forbids them, but Qwen still wrote, e.g.
#   "O arquivo MPAGDP nao contem um registo especifico dedicado ao pastel de nata..."
#   "Embora o pastel de nata nao seja o foco direto dos registos disponiveis, a tradicao..."
#   "O contexto foca-se exclusivamente no adufe..., nao listando outros instrumentos..."
#   "o contexto inclui Manuel Amorim..."
# The reader must only see the people, videos and traditions, never what the
# archive lacks or how the answer was built. Rewording comes first; a
# sentence that is still about the system keeps only its content part, or goes.

_META_REWRITES = [
    # "o contexto inclui/documenta X" -> "o arquivo inclui/documenta X"
    (re.compile(r'\b([Oo]) contexto ((?:tambem|também|ainda|igualmente) )?'
                r'(?=(?:inclui|documenta|revela|mostra|apresenta|descreve|refere|menciona|regista|'
                r'destaca|evidencia|cita|traz|reune|reúne)\b)'), r'\1 arquivo \2'),
    (re.compile(r'\b(?:[Dd]e acordo com|[Ss]egundo|[Cc]om base n)o?\s*(?:o )?contexto(?: fornecido)?,\s*'), ''),
    (re.compile(r'\b[Nn]as descobertas culturais,\s*'), ''),
    (re.compile(r'\bno contexto (?:fornecido|dispon[ií]vel|dado|apresentado)\b'), 'no arquivo'),
    # the answer talks about the traditions, not about the archive: drop the
    # adverbial 'no arquivo' ("No arquivo pode ve-los em...", "... diversa no arquivo.")
    (re.compile(r'(?:(?<=^)|(?<=[.!?]\s))[Nn]o arquivo(?: d[ae] MPAGDP| MPAGDP)?,?\s+(\w)'),
     lambda m: m.group(1).upper()),
    (re.compile(r',? no arquivo(?: d[ae] MPAGDP| MPAGDP)?(?=[.,;:!?])'), ''),
]
_META_STRONG_RE = re.compile(
    r'\bcontexto (?:fornecido|dispon[ií]vel|dado|apresentado)\b'
    r'|\b[Oo] contexto (?:foca|centra|limita|n[aã]o|apenas|s[oó]|refere-se)'
    r'|\bContexto (?:Direto|de Descobertas|de Comunidade)\b'
    r'|\bregistos? (?:dispon[ií]ve\w*|espec[ií]fico)'
    r'|\binforma[cç][aã]o (?:fornecida|dispon[ií]vel)\b|\bbase de dados\b'
    r'|\bfoco dire(?:c)?to\b|\bmaterial (?:documentado )?mais pr[oó]ximo\b'
    r'|\bn[aã]o (?:h[aá]|existe|existem) (?:um |uma |qualquer |nenhum |nenhuma )?(?:registo|informa[cç][aã]o|refer[eê]ncia|v[ií]deo)',
)
_ABSENCE_RE = re.compile(
    r'\bn[aã]o (?:cont[eé]m|regista|documenta|inclui|lista|listando|menciona|mencionando|refere|'
    r'apresenta|tem|encontr\w*|(?:é|seja|s[aã]o) o foco)\b',
)
_SCOPE_RE = re.compile(r'\b(?:arquivo|contexto|registos?|documenta[cç][aã]o|base de dados|fontes?)\b', re.I)
_CONCESSIVE_RE = re.compile(r'^(?:Embora|Apesar d[eoa]s?|Ainda que|Se bem que|Mesmo que)\b')
_SPLIT_POINT_RE = re.compile(r',\s+|\s+(?=(?:mas|no entanto|contudo|todavia|por[eé]m)\b)')
_LEADING_CONNECTOR_RE = re.compile(r'^(?:mas|no entanto|contudo|todavia|por[eé]m|ainda assim),?\s+', re.I)
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ"«“])')


def _is_meta(text):
    return bool(_META_STRONG_RE.search(text)
                or (_ABSENCE_RE.search(text) and _SCOPE_RE.search(text))
                or (_CONCESSIVE_RE.search(text) and _ABSENCE_RE.search(text)))


def _capitalize(text):
    return text[:1].upper() + text[1:]


def _content_part(sentence):
    """The first remainder after a comma or 'mas/no entanto/...' that is no
    longer about the system and reads as a sentence of its own."""
    for split in _SPLIT_POINT_RE.finditer(sentence):
        rest = _LEADING_CONNECTOR_RE.sub('', sentence[split.end():].strip())
        if (len(rest) >= 40 and not _is_meta(rest)
                # not a fragment, and not a verb whose subject was the archive
                and not re.match(r'(?:n[aã]o|\w+ndo|especificamente|como|cont[eé]m|tem|h[aá]|apresenta|'
                                 r'inclui|documenta|regista|existe|existem|oferece|re[uú]ne|mostra)\b', rest, re.I)):
            return _capitalize(rest)
    return None


def remove_meta_statements(answer):
    if not answer:
        return answer
    paragraphs, changed = [], False
    for paragraph in re.split(r'\n\s*\n', answer.strip()):
        for pattern, repl in _META_REWRITES:
            paragraph, n = pattern.subn(repl, paragraph)
            changed |= bool(n)
        kept, dropped_previous = [], False
        for sentence in _SENTENCE_SPLIT_RE.split(paragraph.strip()):
            if dropped_previous:
                sentence = _capitalize(_LEADING_CONNECTOR_RE.sub('', sentence))
            dropped_previous = False
            if sentence.rstrip().endswith('?') or not _is_meta(sentence):
                kept.append(_capitalize(sentence))
                continue
            changed = True
            part = _content_part(sentence)
            logger.info('Removed statement about the system: %r -> %r', sentence, part)
            if part:
                kept.append(part)
            else:
                dropped_previous = True
        if kept:
            paragraphs.append(' '.join(kept))
    if not changed:
        return answer
    return '\n\n'.join(paragraphs) if paragraphs else answer


def clean_answer_text(answer):
    """What every answer goes through before it reaches a reader."""
    return remove_meta_statements(strip_broken_links(answer))


# ==================================================
# public entry point + answer cache
# ==================================================

def _answer_cache_key(question, history):
    payload = json.dumps({
        'question': question,
        'history': history or [],
        'model': _answer_model(),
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
