'''
/ai/rag/ragQuery.py
-> builds the exploration prompt from retrieved graph context and generates an answer
'''

import json
import os
import requests
from dotenv import load_dotenv
import anthropic

from ai.rag.retrieval import retrieve_exploration_context

load_dotenv()
MODEL_NAME = 'claude-sonnet-5'
OLLAMA_CHAT_URL = os.getenv('OLLAMA_CHAT_URL', 'http://localhost:11434/api/chat')


def build_exploration_prompt(direct_context, discovery_context, community_context, question):
    return f"""Es um especialista no arquivo da Musica Portuguesa a Gostar Dela Propria (MPAGDP), que documenta nao so musica mas tambem poesia, danca, artesanato, gastronomia, religiao, festas, historias de vida, paisagens sonoras, cultura cigana, medicina popular e muitas outras dimensoes da cultura popular portuguesa. Responde a pergunta do utilizador baseando-te APENAS no contexto fornecido.

A tua resposta deve ter no maximo 4 paragrafos no total, preferencialmente 3 para perguntas simples. Usa apenas prosa fluida, sem titulos, cabecalhos markdown, listas ou numeracao.

Primeiro, usando o 'Contexto Direto', apresenta os factos mais relevantes sobre artistas, instrumentos, regioes e categorias relacionados com a pergunta. Sempre que o contexto incluir o link de um video especifico (secao "Videos (titulo -> link)"), refere o titulo exacto e inclui o link no formato [Titulo exacto](link), para que o utilizador possa encontrar esse video. Se nao houver contexto direto, indica-o brevemente.

Depois, usa no maximo dois paragrafos curtos para desenvolver descobertas relevantes. Mantem a resposta direta e concisa; nao escrevas como um ensaio longo.

Usando o 'Contexto de Descobertas', procura ACTIVAMENTE ligacoes culturais que vao ALEM da musica e dos artistas em si. O arquivo documenta muitas dimensoes da cultura popular portuguesa para alem da musica: religiao e devocao popular (rezas, bencaos, procissoes, santos, romarias), festas e celebracoes comunitarias, agricultura e vida rural, o ciclo do Natal e das festas sazonais, gastronomia tradicional, a vida costeira e a pesca, medicina popular, artesanato e oficios tradicionais (incluindo a construcao de instrumentos), poesia e tradicao oral, cultura cigana e romani, historias de vida e emigracao, paisagens sonoras, danca e coreografia, lendas e contos, rituais funebres, e carnaval.

Cobre no maximo tres ligacoes distintas, e apenas quando estiverem claramente sustentadas pelo contexto. Da preferencia a citacoes diretas das secoes "Transcricao do video" e "Descricao visual" quando forem relevantes. Sempre que mencionares um video cujo link esteja no contexto, inclui o titulo exacto e o link no formato [Titulo exacto](link).

Nao forces ligacoes culturais nem infiras factos a partir de uma regiao, instrumento, titulo ou identidade. Distingue factos documentados de interpretacoes e omite qualquer interpretacao sem evidencia direta. Nunca inventes informacao, citacoes ou links.

Se forem uteis, inclui 2 ou 3 perguntas de seguimento em portugues no quarto paragrafo, separadas por ponto e virgula. Omite-as se nao acrescentarem valor.

**Regras:**
- Se uma das tres partes nao tiver contexto para a sustentar, omite-a completamente — mas nunca substituas a parte omitida por um titulo a dizer que foi omitida.
- Nunca uses cabecalhos markdown ("#", "##") nem numeracao ("1.", "2.", "3.") em lado nenhum da resposta.
- Escreve em portugues.
- Sê conciso e desperta curiosidade.
- A resposta inteira nunca pode ultrapassar 4 paragrafos.
- Sempre que o contexto fornecer o link de um video, cita-o sempre no mesmo formato: titulo exacto + link markdown, [Titulo exacto](link) — nunca uses "->", parenteses a seguir ao titulo, ou um URL nu sem o titulo, para que todos os links da resposta tenham a mesma aparencia.
- NAO inventes informacao que nao esteja no contexto — isto aplica-se tambem a links: NUNCA inventes, adivinhes ou alteres um link. So cites um link se ele aparecer literalmente no contexto fornecido.
- Podes mencionar outras dimensoes culturais para alem da musica, mas apenas quando forem diretamente relevantes e sustentadas pelo contexto.

---
**Contexto Direto:**
{direct_context}

**Contexto de Descobertas:**
{discovery_context}

**Contexto de Comunidade:**
{community_context}
---

**Pergunta:** {question}

**Resposta:**
"""


def generate_exploration_answer(prompt, provider='anthropic', model_name=None):
    if provider == 'anthropic':
        selected_model = model_name or MODEL_NAME
        try:
            response = anthropic.Anthropic().messages.create(
                model=selected_model,
                max_tokens=1800,
                messages=[{'role': 'user', 'content': prompt}],
            )
            return next(
                (block.text for block in response.content if block.type == 'text'),
                'No response content found.',
            )
        except anthropic.APIError as e:
            return f"Error from Anthropic API: {e}"
        except Exception as e:
            return f"An unexpected error occurred: {e}"

    if provider == 'ollama':
        if not model_name:
            raise ValueError("An Ollama model name is required.")
        try:
            request_data = {
                'model': model_name,
                'messages': [{'role': 'user', 'content': prompt}],
                'stream': True,
                'options': {
                    'num_ctx': int(os.getenv('OLLAMA_NUM_CTX', '32768')),
                    'num_predict': int(os.getenv('OLLAMA_NUM_PREDICT', '1800')),
                },
            }
            if model_name.lower().startswith(('qwen3.8', 'qwen3.6')):
                request_data['think'] = False

            answer_parts = []
            with requests.post(
                OLLAMA_CHAT_URL,
                json=request_data,
                stream=True,
                timeout=(10, int(os.getenv('OLLAMA_TIMEOUT_SECONDS', '1800'))),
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

            answer = ''.join(answer_parts)
            if not answer:
                raise ValueError("Ollama returned no message content.")
            return answer
        except (requests.RequestException, ValueError) as e:
            return f"Error from Ollama ({model_name}): {e}"

    raise ValueError(f"Unsupported exploration model provider: {provider}")


def answer_question_with_exploration(
    question, artist_relationships, name_to_artists,
    community_hierarchy, text_token_index, artist_texts,
    chunk_vectors=None, chunk_meta=None, provider='anthropic', model_name=None,
):
    ctx = retrieve_exploration_context(
        question, artist_relationships, name_to_artists,
        community_hierarchy, text_token_index, artist_texts,
        chunk_vectors=chunk_vectors, chunk_meta=chunk_meta,
    )

    direct_context = '\n\n'.join(ctx['direct']) if ctx['direct'] else ''
    discovery_context = '\n\n'.join(ctx['discoveries']) if ctx['discoveries'] else ''
    community_context = ctx.get('community_summary', '') or ''

    if not direct_context and not discovery_context:
        return "Nao encontrei informacao relevante no arquivo para responder a essa pergunta."

    prompt = build_exploration_prompt(direct_context, discovery_context, community_context, question)
    return generate_exploration_answer(
        prompt,
        provider=provider,
        model_name=model_name,
    )


def answerExplorationQuestion(question):
    """
    Public entry point used by the Flask route: pulls the cached graph state
    built by ai.rag.setup.initRag/rebuildRag and answers the question.
    """
    from ai.rag.setup import getRagState

    state = getRagState()
    return answer_question_with_exploration(
        question,
        state.artist_relationships,
        state.name_to_artists,
        state.community_hierarchy,
        state.text_token_index,
        state.artist_texts,
        chunk_vectors=state.chunk_vectors,
        chunk_meta=state.chunk_meta,
    )
