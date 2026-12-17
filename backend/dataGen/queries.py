'''
/dataGen/queries.py
-> define all the methods for user prompt handle/process
'''

from database.setup import db, executeQueriesSQL, recordInteraction
from database.models import serializeProjectMinimal
from ai.llm.setup import (
    MODEL_NAME, OLLAMA_CHAT_URL, OLLAMA_KEEP_ALIVE, OLLAMA_NUM_CTX, queryLLM,
)
from dataGen.queryFallback import applyFallback
from ai.llm import claude
import requests
import random
import logging
import os
import re
import sqlite3

# ==================================================
# methods
# ==================================================

logger = logging.getLogger(__name__)

CONTEXT_INTENT_SYSTEM_PROMPT = """Classify whether the user explicitly requests a comparison
with the current project. Return exactly one label and nothing else:
author-equal, author-different, category-equal, category-different,
instruments-equal, instruments-different, location-equal, location-different,
date-equal, date-different, or none-none.

Use an equal/different label only for explicit comparison wording such as
"same", "different", "similar", "another", or "like this". A plain artist,
place, date, instrument, or search term must be none-none.

Examples:
"mais deste autor" -> author-equal
"outro autor" -> author-different
"mesma categoria" -> category-equal
"noutro sítio" -> location-different
"com os mesmos instrumentos" -> instruments-equal
"fado" -> none-none
"projetos em Viana do Castelo" -> none-none
"""


def detectContextualIntent(prompt):
    """
    Use the router model to detect if the user prompt contains contextual references.
    Returns tuple: (field, operator) where:
    - field: 'category', 'author', 'location', 'date', or None
    - operator: 'equal', 'different', or None
    """
    if claude.using_claude():
        try:
            output, _ = claude.complete(
                prompt, system=CONTEXT_INTENT_SYSTEM_PROMPT, max_tokens=1024,
                model=claude.ANTHROPIC_SEARCH_MODEL, purpose='router',
            )
        except claude.ClaudeError as exc:
            logger.warning("Claude contextual-intent classification failed: %s", exc)
            return (None, None)
        return _parse_intent(output.strip().lower())

    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                'model': MODEL_NAME,
                'messages': [
                    {'role': 'system', 'content': CONTEXT_INTENT_SYSTEM_PROMPT},
                    {'role': 'user', 'content': prompt},
                ],
                'stream': False,
                'think': False,
                'keep_alive': OLLAMA_KEEP_ALIVE,
                'options': {
                    'temperature': 0,
                    'num_ctx': OLLAMA_NUM_CTX,
                    'num_predict': 20,
                },
            },
            timeout=(10, int(os.getenv('OLLAMA_ROUTER_TIMEOUT_SECONDS', '300'))),
        )
        response.raise_for_status()
        payload = response.json()
        output = payload.get('message', {}).get('content', '').strip().lower()
    except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
        logger.warning("Qwen contextual-intent classification failed: %s", exc)
        return (None, None)
    return _parse_intent(output)


_INTENT_RE = r'(author|category|location|date|instruments)-(equal|different)|none-none'


def _parse_intent(output):
    # exact label expected; a model that adds a word around it still counts
    match = re.fullmatch(_INTENT_RE, output) or re.search(_INTENT_RE, output)
    if match:
        output = match.group(0)
    match = re.fullmatch(
        r'(author|category|location|date|instruments)-(equal|different)|none-none',
        output,
    )
    if not match:
        logger.warning("Model returned an invalid contextual-intent label: %r", output)
        return (None, None)
    if output == 'none-none':
        return (None, None)
    return (match.group(1), match.group(2))

class _EscapedProject:
    """Read-only view of a project whose text fields are safe to embed in a
    single-quoted SQL literal (apostrophes doubled, e.g. Nicotine''s)."""

    def __init__(self, project):
        self._project = project

    def __getattr__(self, name):
        value = getattr(self._project, name)
        if isinstance(value, str):
            return value.replace("'", "''")
        return value


def buildContextualQuery(contextType, operator, project):
    """
    Build a SQL query directly based on the context type, operator, and project data.
    Returns a dict with query, description, and field info.

    Args:
        contextType: 'category', 'author', 'location', 'date', or 'instruments'
        operator: 'equal' or 'different'
        project: Project object with the current project data
    """
    # An empty field would become LIKE '%%' and match the whole archive, so
    # let the caller fall back to the normal LLM path instead.
    rawValue = project.date if contextType == 'date' else getattr(project, contextType, None)
    if not rawValue or not str(rawValue).strip():
        return None

    # Extract year from date (handle both string and datetime objects)
    year = str(project.date.year) if hasattr(project.date, 'year') else str(project.date or '')[:4]
    project = _EscapedProject(project)

    if operator == 'equal':
        queries = {
            'category': {
                'query': f"SELECT * FROM projects WHERE category LIKE '%{project.category}%';",
                'description': f"Projetos do género {project.category}",
                'field': 'category',
                'value': project.category
            },
            'author': {
                'query': f"SELECT * FROM projects WHERE author LIKE '%{project.author}%';",
                'description': f"Projetos de {project.author}",
                'field': 'author',
                'value': project.author
            },
            'location': {
                'query': f"SELECT * FROM projects WHERE location LIKE '%{project.location}%';",
                'description': f"Projetos em {project.location}",
                'field': 'location',
                'value': project.location
            },
            'date': {
                'query': f"SELECT * FROM projects WHERE date LIKE '%{year}%';",
                'description': f"Projetos de {year}",
                'field': 'date',
                'value': year
            },
            'instruments': {
                'query': f"SELECT * FROM projects WHERE instruments LIKE '%{project.instruments}%';",
                'description': f"Projetos com {project.instruments}",
                'field': 'instruments',
                'value': project.instruments
            }
        }
    else:  # operator == 'different'
        queries = {
            'category': {
                'query': f"SELECT * FROM projects WHERE category NOT LIKE '%{project.category}%';",
                'description': f"Projetos de género diferente de {project.category}",
                'field': 'category',
                'value': project.category
            },
            'author': {
                'query': f"SELECT * FROM projects WHERE author NOT LIKE '%{project.author}%';",
                'description': f"Projetos de outros autores (não {project.author})",
                'field': 'author',
                'value': project.author
            },
            'location': {
                'query': f"SELECT * FROM projects WHERE location NOT LIKE '%{project.location}%';",
                'description': f"Projetos de outras localizações (não {project.location})",
                'field': 'location',
                'value': project.location
            },
            'date': {
                'query': f"SELECT * FROM projects WHERE date NOT LIKE '%{year}%';",
                'description': f"Projetos de outros anos (não {year})",
                'field': 'date',
                'value': year
            },
            'instruments': {
                'query': f"SELECT * FROM projects WHERE instruments NOT LIKE '%{project.instruments}%';",
                'description': f"Projetos com outros instrumentos (não {project.instruments})",
                'field': 'instruments',
                'value': project.instruments
            }
        }

    info = queries.get(contextType)
    if not info:
        return None
    # only the SQL needs escaped quotes; descriptions are shown to the user
    return dict(
        info,
        description=info['description'].replace("''", "'"),
        value=str(info['value']).replace("''", "'"),
    )

_TAG_RE = re.compile(r'^[\s*`_]*(QUERY|DESC)[\s*`_]*:[\s*`_]*(.*)$', re.IGNORECASE)


def _escapeLiteral(value):
    return str(value).replace("'", "''")


def _promptFallback(prompt):
    """Builds plain title/keyword queries from the user's own words so the
    fallback chain (keywords -> split words -> random) can still run when
    the model is unavailable or returns unusable SQL."""
    term = _escapeLiteral(prompt.strip()[:200])
    return applyFallback([
        f"SELECT * FROM projects WHERE title LIKE '%{term}%' OR keywords LIKE '%{term}%';"
    ])


def stripQueries(text):

    result = {
        "queries": [],
        "descriptions": [],
        "results": []
    }

    lines = text.strip().split('\n')
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        tag = _TAG_RE.match(line)
        tagName = tag.group(1).upper() if tag else None

        # isolate query
        if tagName == 'QUERY':
            query = tag.group(2).strip().strip('`').strip()

            # If query is empty or just whitespace, check the next line
            if not query:
                i += 1
                if i < len(lines):
                    next_line = lines[i].strip()
                    # Make sure next line is actual SQL, not another tag
                    if next_line and not _TAG_RE.match(next_line):
                        query = next_line.strip('`').strip()

            if query:
                if not query.endswith(';'):
                    query += ';'
                result["queries"].append(query)

        # isolate description
        elif tagName == 'DESC':
            result["descriptions"].append(tag.group(2).strip().strip('*').strip())

        i += 1

    return result

# ==================================================
# main
# ==================================================

def handleQuery(data):
    #print(data)

    currentPrompt = str(data.get("currentPrompt") or "").strip()
    currentProjectId = data.get("currentProjectId")
    previousQueries = data.get("previousQueries") or []
    if not isinstance(previousQueries, list):
        previousQueries = []

    contextProject = None
    contextType = None
    contextOperator = None

    # Check if user is on a project page and uses contextual references
    if currentProjectId:
        contextType, contextOperator = detectContextualIntent(currentPrompt)

    # If contextual intent detected, build query directly in Python (fast path)
    if contextType and contextOperator:
        from database.models import Project
        project = db.session.get(Project, currentProjectId)
        queryInfo = None

        if project:
            #print(f"DEBUG: Contextual intent '{contextType}-{contextOperator}' detected! Building query directly.")

            contextProject = {
                "title": project.title,
                "author": project.author,
                "id": project.id
            }

            # Build SQL query directly without LLM
            queryInfo = buildContextualQuery(contextType, contextOperator, project)

        if project and queryInfo:
            result = {
                "queries": [queryInfo['query']],
                "descriptions": [queryInfo['description']],
            }

            rawResults = executeQueriesSQL(result["queries"])

            # Check if any results were found
            has_results = any(len(queryResult) > 0 for queryResult in rawResults)

            # Apply fallback system if no results
            if not has_results:
                #print("DEBUG: No contextual results found - applying fallback system")
                fallback_result = applyFallback(result["queries"])

                # Update result with fallback data
                result["queries"] = fallback_result["queries"]
                result["descriptions"] = fallback_result["descriptions"]
                rawResults = fallback_result["results"]
                result["fallback_applied"] = True
                result["fallback_level"] = fallback_result["fallback_level"]
            else:
                result["fallback_applied"] = False

            # Shuffle results before serialization
            for queryResult in rawResults:
                random.shuffle(queryResult)

            result["results"] = [
                [serializeProjectMinimal(p) for p in queryResult]
                for queryResult in rawResults
            ]
            result["contextProject"] = contextProject

            return result

    # Default path: Use LLM for normal queries
    #print("DEBUG: Using LLM for query generation")
    rawResults = None
    try:
        modelOutput = queryLLM(currentPrompt, previousQueries)
        recordInteraction(data, modelOutput)
        result = stripQueries(modelOutput)
        rawResults = executeQueriesSQL(result["queries"])
    except (RuntimeError, ValueError, sqlite3.Error) as exc:
        # model down/timed out, unusable SQL, or SQL rejected by the read-only
        # authorizer: still answer with the keyword/random fallback chain
        logger.warning("LLM query path failed, using fallback: %s", exc)
        fallback_result = _promptFallback(currentPrompt)
        result = {
            "queries": fallback_result["queries"],
            "descriptions": fallback_result["descriptions"],
            "fallback_applied": True,
            "fallback_level": fallback_result["fallback_level"],
        }
        rawResults = fallback_result["results"]
        for queryResult in rawResults:
            random.shuffle(queryResult)
        result["results"] = [
            [serializeProjectMinimal(project) for project in queryResult]
            for queryResult in rawResults
        ]
        return result

    # Check if any results were found
    has_results = any(len(queryResult) > 0 for queryResult in rawResults)

    # Apply fallback system if no results
    if not has_results:
        #print("DEBUG: No results found - applying fallback system")
        fallback_result = applyFallback(result["queries"])

        # Update result with fallback data
        result["queries"] = fallback_result["queries"]
        result["descriptions"] = fallback_result["descriptions"]
        rawResults = fallback_result["results"]
        result["fallback_applied"] = True
        result["fallback_level"] = fallback_result["fallback_level"]
    else:
        result["fallback_applied"] = False

        # Check if we should add keyword expansion
        # Count total projects and main terms
        from dataGen.queryFallback import extractTermsFromQueries, buildMultiTermFallback, hasDuplicateProjects

        total_projects = sum(len(queryResult) for queryResult in rawResults)
        extracted = extractTermsFromQueries(result["queries"])
        main_terms = extracted['terms']
        date_filter = extracted['dateTerm']

        #print(f"DEBUG: Total projects: {total_projects}, Main terms count: {len(main_terms)}")

        # If 2 or fewer main terms and less than 10 total projects, add keyword search
        if len(main_terms) <= 2 and len(main_terms) > 0 and total_projects < 10:
            #print(f"DEBUG: Checking keyword expansion group for terms: {main_terms}")

            # Build keyword search with OR joining all terms
            keyword_query_info = buildMultiTermFallback(main_terms, date_filter)
            keyword_results = executeQueriesSQL([keyword_query_info['query']])[0]

            # Only add if we got results from keyword search and they're not duplicates
            if keyword_results and len(keyword_results) > 0:
                # Check if keyword results are duplicate of existing results
                existingGroups = [{'results': r} for r in rawResults]
                isDuplicate = hasDuplicateProjects(keyword_results, existingGroups)

                # if isDuplicate:
                #     print(f"DEBUG: Skipping keyword expansion - duplicate projects ({len(keyword_results)} projects)")
                # else:
                #     print(f"DEBUG: Adding keyword expansion with {len(keyword_results)} additional projects")
                result["queries"].append(keyword_query_info['query'])
                result["descriptions"].append(keyword_query_info['description'])
                rawResults.append(keyword_results)

    # Shuffle results before serialization
    for queryResult in rawResults:
        random.shuffle(queryResult)

    # Minimize payload for explore results
    result["results"] = [
        [serializeProjectMinimal(project) for project in queryResult]
        for queryResult in rawResults
    ]

    #print(result)

    return result