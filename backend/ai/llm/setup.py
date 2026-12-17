# /ai/llm/setup.py

import requests
from dotenv import load_dotenv
import os
import re

from ai.llm import claude

load_dotenv()

# ==================================================
# global vars
# ==================================================

MODEL_NAME = os.getenv('QWEN_MODEL', 'qwen3.8:27b')
OLLAMA_CHAT_URL = os.getenv(
    'OLLAMA_CHAT_URL',
    'http://localhost:11434/api/chat',
)
# One num_ctx/keep_alive for every call on the same model: Ollama reloads the
# whole model when a request asks for a different context size.
OLLAMA_NUM_CTX = int(os.getenv('OLLAMA_NUM_CTX', '16384'))
OLLAMA_KEEP_ALIVE = os.getenv('OLLAMA_KEEP_ALIVE', '-1')
try:
    OLLAMA_KEEP_ALIVE = int(OLLAMA_KEEP_ALIVE)
except ValueError:
    pass  # duration strings such as '30m' are passed through

SQL_SYSTEM_PROMPT = """Generate SQLite SELECT queries for the projects table only.
Return exactly one DESC: line and one QUERY: line for each requested query.
Write descriptions in natural Portuguese, without punctuation. Put each SQL
query on one line. Never emit write statements, comments, multiple statements,
or queries for tables other than projects.

Available fields: title, author, category, date, location, instruments,
direction, sound, production, support, assistance, research, keywords.
Use LIKE '%value%' for text fields and preserve exact author names. Group OR
conditions in parentheses when combined with AND.

What the fields hold:
- author is the performer (person or group); search a person's name in author
  OR title.
- location is "terra, concelho, distrito" (e.g. 'Ourique, Beja'). Regions
  (Minho, Alentejo, Trás-os-Montes, Beira, Algarve, Ribatejo, Douro) appear only
  in keywords, so search a region in keywords OR location.
- category is one of: Música narrativa, Música instrumental, Música
  secular/festiva/comunidade, Poesia, Dança, Música para dança, História de
  vida, Música sacro-profana, Música de trabalho, Religião, História,
  Filmes/Docs., Música infantil, Paisagem Sonora, Artesanato, Gastronomia,
  Entrevista. Map the topic to the closest one (doces, receitas, comida ->
  Gastronomia).
- keywords is a comma list of genres, instruments, people and places.
Split a multi-word topic into its key words and match each one separately in
title, category or keywords, using a short stem so inflections also match
('%alentej%' for alentejano/alentejanos, '%cant%' for cantar/cantares).
Words such as vídeo, vídeos, projeto or projetos are not filters. For dates before/after use
date < or date > 'YYYY-MM-DD'; a year uses date LIKE '%YYYY%'. For newest or
oldest items use ORDER BY date DESC or ASC LIMIT 1.

<ACTION>RESET</ACTION> means build a fresh query from <PROMPT>.
<ACTION>MERGE</ACTION> means preserve the previous SQL WHERE condition from
<PREV_SQL> and add the new condition with AND.

Examples:
RESET: fado -> DESC: Projetos de fado
QUERY: SELECT * FROM projects WHERE title LIKE '%fado%' OR category LIKE '%fado%'
RESET: dança antes de 2024 -> DESC: Dança publicada antes de 2024
QUERY: SELECT * FROM projects WHERE category LIKE '%dança%' AND date < '2024-01-01'
RESET: cantares alentejanos -> DESC: Cantares do Alentejo
QUERY: SELECT * FROM projects WHERE (title LIKE '%cant%' OR keywords LIKE '%cant%') AND (keywords LIKE '%alentej%' OR location LIKE '%alentej%')
"""

MERGE_CONNECTORS = {'e', 'com', 'em', 'de', 'na', 'no', 'do', 'da', 'à', 'ao', 'sem', 'que'}
NOISE_WORDS = {'enganei-me', 'queria', 'dizer', 'são', 'interessantes', 'vamos', 'ver', 'vídeos', 'projetos', 'mostra'}

# ==================================================
# methods
# ==================================================

def process_prompt_for_action(currentPrompt, previousQueries):

    if not previousQueries:
        return 'RESET'
    
    words = currentPrompt.lower().split()
    
    #significant_words = [w for w in words if w not in NOISE_WORDS]
    significant_words = words
    
    if not significant_words:
        return 'MERGE' 

    first_significant_word = significant_words[0]
    
    if first_significant_word in MERGE_CONNECTORS:
        return 'MERGE'
    else:
        return 'RESET'


def queryLLM(currentPrompt, previousQueries):
    action = process_prompt_for_action(currentPrompt, previousQueries)

    # Only include PREV_SQL if action is MERGE
    if action == 'MERGE' and previousQueries:
        previousSection = "\n".join(previousQueries)
        formattedPrompt = (
            f"<ACTION>{action}</ACTION>\n"
            f"<PREV_SQL>{previousSection}</PREV_SQL>\n"
            f"<PROMPT>{currentPrompt}</PROMPT>"
        )
    else:
        formattedPrompt = (
            f"<ACTION>{action}</ACTION>\n"
            f"<PROMPT>{currentPrompt}</PROMPT>"
        )

    # print(f"DEBUG ACTION: {action}")
    # print(f"DEBUG PROMPT INJECTED:\n{formattedPrompt}")

    if claude.using_claude():
        answer, _ = claude.complete(
            formattedPrompt, system=SQL_SYSTEM_PROMPT, max_tokens=2048,
            model=claude.ANTHROPIC_SEARCH_MODEL, purpose='search-query',
        )
        return _validate_queries(answer)

    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                'model': MODEL_NAME,
                'messages': [
                    {'role': 'system', 'content': SQL_SYSTEM_PROMPT},
                    {'role': 'user', 'content': formattedPrompt},
                ],
                'stream': False,
                'think': False,
                'keep_alive': OLLAMA_KEEP_ALIVE,
                'options': {
                    'temperature': 0,
                    'num_ctx': OLLAMA_NUM_CTX,
                    'num_predict': int(os.getenv('OLLAMA_QUERY_NUM_PREDICT', '500')),
                },
            },
            timeout=(10, int(os.getenv('OLLAMA_QUERY_TIMEOUT_SECONDS', '900'))),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Qwen query generation failed: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError(f"Qwen returned invalid JSON: {exc}") from exc

    answer = payload.get('message', {}).get('content') if isinstance(payload, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Qwen returned no query-generation content.")
    return _validate_queries(answer)


def _validate_queries(answer):
    # same tolerant tag syntax as dataGen.queries.stripQueries (markdown bold,
    # backticks, any case). This check is defence in depth only: the SQL runs
    # on a read-only connection whose authorizer allows reads of projects only.
    queries = re.findall(r'(?im)^[\s*`_]*QUERY[\s*`_]*:[\s*`_]*(.+?)\s*$', answer)
    if not queries:
        raise ValueError("Model output did not contain a QUERY: SELECT line.")
    for query in queries:
        statement = query.strip().strip('`').strip().rstrip(';').strip()
        if (
            not re.match(r'^SELECT\b', statement, re.IGNORECASE)
            or not re.search(r'\bFROM\s+projects\b', statement, re.IGNORECASE)
            or ';' in statement
            or re.search(r'--|/\*|\*/', statement)
        ):
            raise ValueError("Model generated SQL outside the allowed SELECT projects format.")

    return answer