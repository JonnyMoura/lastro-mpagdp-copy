'''
/ai/llm/claude.py
-> every Claude call (answers, search query, router) when LLM_PROVIDER=anthropic

LLM_PROVIDER=ollama keeps the local Qwen path for development; on the server
Ollama then only serves bge-m3 for question embeddings.
'''

import logging
import os
import threading
import time

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'ollama').strip().lower()
ANTHROPIC_MODEL = os.getenv('ANTHROPIC_MODEL', 'claude-sonnet-5-5')
# The search query and the router only need a short structured reply; they can
# run on a cheaper, faster model (e.g. claude-haiku-5-5) without touching answers.
ANTHROPIC_SEARCH_MODEL = os.getenv('ANTHROPIC_SEARCH_MODEL', '').strip() or ANTHROPIC_MODEL
# 'low' is the recommended starting point for content generation and search on
# Claude Sonnet 5.5: adaptive thinking stays on but is skipped for most requests.
ANTHROPIC_EFFORT = os.getenv('ANTHROPIC_EFFORT', 'low')
ANTHROPIC_TIMEOUT_SECONDS = float(os.getenv('ANTHROPIC_TIMEOUT_SECONDS', '120'))

# Server-side refusal fallback (re-runs a declined request on another model in
# the same call). Only these models accept fallbacks="default"; archive
# questions are unlikely to be declined, this just avoids a failed answer.
_FALLBACK_MODELS = {'claude-sonnet-5-5', 'claude-opus-5-5', 'claude-opus-5'}
_FALLBACK_BETA = 'server-side-fallback-2026-07-01'


def using_claude():
    return LLM_PROVIDER == 'anthropic'


# Defaults that depend on the provider: a local GPU/CPU writes one answer at
# a time, the API many.
DEFAULT_PARALLEL_ANSWERS = 4 if using_claude() else 1


class ClaudeError(RuntimeError):
    pass


_client = None
_client_lock = threading.Lock()

# running totals, for cost checks in tests and logs
usage_totals = {'requests': 0, 'input_tokens': 0, 'output_tokens': 0}
_usage_lock = threading.Lock()


def _get_client():
    global _client
    import anthropic  # only needed when LLM_PROVIDER=anthropic

    with _client_lock:
        if _client is None:
            # credentials: ANTHROPIC_API_KEY from .env / the environment
            _client = anthropic.Anthropic(timeout=ANTHROPIC_TIMEOUT_SECONDS)
        return _client


def complete(user, system=None, max_tokens=4096, model=None, effort=None, purpose='answer'):
    """
    One Messages API call. Returns (text, stop_reason); raises ClaudeError
    when the API fails, declines or returns no text.
    """
    import anthropic

    model = model or ANTHROPIC_MODEL
    params = {
        'model': model,
        'max_tokens': max_tokens,
        'messages': [{'role': 'user', 'content': user}],
        'output_config': {'effort': effort or ANTHROPIC_EFFORT},
    }
    if system:
        params['system'] = system

    client = _get_client()
    started = time.monotonic()
    try:
        if model in _FALLBACK_MODELS:
            response = client.beta.messages.create(
                betas=[_FALLBACK_BETA], fallbacks='default', **params,
            )
        else:
            response = client.messages.create(**params)
    except anthropic.AuthenticationError as e:
        raise ClaudeError('Claude API key rejected (check ANTHROPIC_API_KEY).') from e
    except anthropic.PermissionDeniedError as e:
        raise ClaudeError(f'Claude API key lacks access to {model}.') from e
    except anthropic.NotFoundError as e:
        raise ClaudeError(f'Unknown Claude model {model!r}.') from e
    except anthropic.RateLimitError as e:
        raise ClaudeError('Claude API rate limit reached.') from e
    except anthropic.APIStatusError as e:
        raise ClaudeError(f'Claude API error {e.status_code}: {e.message}') from e
    except anthropic.APIConnectionError as e:
        raise ClaudeError(f'Claude API unreachable: {e}') from e

    usage = response.usage
    with _usage_lock:
        usage_totals['requests'] += 1
        usage_totals['input_tokens'] += usage.input_tokens or 0
        usage_totals['output_tokens'] += usage.output_tokens or 0
    thought = any(block.type == 'thinking' for block in response.content)
    logger.info(
        'Claude %s (%s): %s in / %s out tokens%s, %.1fs, stop=%s',
        purpose, response.model, usage.input_tokens, usage.output_tokens,
        ' (with thinking)' if thought else '', time.monotonic() - started, response.stop_reason,
    )

    if response.stop_reason == 'refusal':
        category = getattr(response.stop_details, 'category', None) if response.stop_details else None
        raise ClaudeError(f'Claude declined the request ({category}).')
    text = ''.join(block.text for block in response.content if block.type == 'text').strip()
    if not text:
        raise ClaudeError('Claude returned no text.')
    return text, response.stop_reason
