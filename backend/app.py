'''
/app.py
-> main file of the flask app
'''

from flask import Flask, Response, jsonify, request, abort
import hmac
import json
import logging
import os
from dotenv import load_dotenv
load_dotenv()

from sqlalchemy import func
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from dataGen.queries import handleQuery
from dataGen.suggestions import getSuggestions

from database.setup import db, initDatabase, cleanInteractions
from database.fetchData import fetchCSV
from database.models import Project, Interaction

from ai.rag.setup import initRag, rebuildRag
from ai.rag.ragQuery import answerExplorationQuestionWithVideos, ModelBusyError
from ai.rag import answerJobs

from utilities.scheduler.setup import initScheduler, cleanScheduler
from utilities.cors.setup import initCors
from utilities.ratelimit.setup import initRateLimiter, limiter

logging.basicConfig(level=os.getenv('LOG_LEVEL', 'INFO'))
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Behind nginx/another reverse proxy set TRUST_PROXY_HOPS=1 so the rate
# limiter sees the real client IP instead of the proxy's.
_proxyHops = int(os.getenv('TRUST_PROXY_HOPS', '0'))
if _proxyHops > 0:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=_proxyHops, x_proto=_proxyHops, x_host=_proxyHops)

MAX_QUESTION_CHARS = int(os.getenv('MAX_QUESTION_CHARS', '1000'))
EXPLORE_RATE_LIMIT = os.getenv('EXPLORE_RATE_LIMIT', '5 per minute;30 per hour')
ADMIN_TOKEN = os.getenv('ADMIN_TOKEN', '')
# project fields too large for list endpoints (only /projects/<id> sends them)
_LIST_EXCLUDED_FIELDS = ('audio_transcription', 'visual_description')

initDatabase(app)
initRag(app)
initCors(app)
initRateLimiter(app)
initScheduler(app)

# ==================================================
# helpers
# ==================================================

def _serializeListItem(project):
    data = project.serialize()
    for field in _LIST_EXCLUDED_FIELDS:
        data.pop(field, None)
    return data

def _jsonList(projects):
    data = []
    for project in projects:
        try:
            data.append(_serializeListItem(project))
        except Exception as e:
            logger.warning("Error serializing project %s: %s", project.id, e)
    return Response(json.dumps(data, ensure_ascii=False), mimetype='application/json; charset=utf-8')

def _requireAdmin():
    """Admin routes are disabled (404) unless ADMIN_TOKEN is set, and then
    need 'Authorization: Bearer <ADMIN_TOKEN>' or 'X-Admin-Token'."""
    if not ADMIN_TOKEN:
        abort(404)
    header = request.headers.get('Authorization', '')
    supplied = header[7:] if header.startswith('Bearer ') else request.headers.get('X-Admin-Token', '')
    if not hmac.compare_digest(supplied.encode(), ADMIN_TOKEN.encode()):
        abort(401)

def _jsonBody():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None

@app.errorhandler(HTTPException)
def handle_http_error(e):
    return jsonify({"error": e.name, "message": e.description}), e.code

@app.errorhandler(Exception)
def handle_unexpected_error(e):
    logger.exception("Unhandled error on %s", request.path)
    return jsonify({"error": "Internal Server Error", "message": "Ocorreu um erro inesperado."}), 500

# ==================================================
# routes
# ==================================================

@app.route('/projects', methods=['GET'])
def get_projects():
    return _jsonList(Project.query.all())

@app.route('/projects/<int:project_id>', methods=['GET'])
def get_project(project_id):
    return jsonify(Project.query.get_or_404(project_id).serialize())

@app.route('/random-projects/<int:count>', methods=['GET'])
def get_random_projects(count):
    count = max(1, min(count, 100))
    return _jsonList(Project.query.order_by(func.random()).limit(count).all())

@app.route('/suggestions/<int:project_id>', methods=['GET'])
def get_suggestions(project_id):
    return jsonify(getSuggestions(Project.query.get_or_404(project_id)))

@app.route('/query', methods=['POST'])
@limiter.limit("20 per minute")
def handle_query():
    data = _jsonBody()
    if data is None or not str(data.get('currentPrompt') or '').strip():
        return jsonify({"error": "Bad Request", "message": "currentPrompt is required."}), 400
    if len(str(data['currentPrompt'])) > MAX_QUESTION_CHARS:
        return jsonify({"error": "Bad Request", "message": "currentPrompt is too long."}), 400
    return jsonify(handleQuery(data))

EXPLORE_ANSWER_PAGE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Explore - Lastro</title>
<style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
        font-family: -apple-system, BlinkMacSystemFont, 'Geist', 'Segoe UI', system-ui, sans-serif;
        background-color: #080808;
        color: #e0e0e0;
        min-height: 100vh;
        display: flex;
        flex-direction: column;
        align-items: center;
        padding: 40px 20px;
    }
    .container { width: 100%; max-width: 640px; }
    h1 { font-size: 20px; margin-bottom: 16px; font-weight: 500; }
    textarea {
        width: 100%; min-height: 90px; padding: 12px; border-radius: 8px;
        border: 1px solid #333; background: #141414; color: #e0e0e0;
        font-size: 15px; resize: vertical; font-family: inherit;
    }
    button {
        margin-top: 12px; padding: 10px 20px; border-radius: 8px; border: none;
        background: #e0e0e0; color: #080808; font-size: 14px; font-weight: 600;
        cursor: pointer;
    }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    #answer {
        margin-top: 24px; line-height: 1.5;
        border-top: 1px solid #222; padding-top: 20px; display: none;
    }
    #status { margin-top: 12px; color: #888; font-size: 14px; }
    #answer p { margin-bottom: 14px; }
    #answer a { color: #9ecbff; }
</style>
</head>
<body>
<div class="container">
    <h1>Explore o arquivo (RAG + Knowledge Graph)</h1>
    <textarea id="question" placeholder="Ex: Quem toca gaita de foles?"></textarea>
    <br>
    <button id="ask">Perguntar</button>
    <div id="status"></div>
    <div id="answer"></div>
    <details id="videosBox" style="display:none;margin-top:1em"><summary>videos (JSON)</summary><pre id="videos" style="white-space:pre-wrap;font-size:12px"></pre></details>
</div>
<script>
    const btn = document.getElementById('ask');
    const questionEl = document.getElementById('question');
    const statusEl = document.getElementById('status');
    const answerEl = document.getElementById('answer');

    function escapeHtml(text) {
        return text.replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
    }

    // render [Titulo](https://vimeo.com/...) links and paragraphs safely
    function renderAnswer(answer) {
        const html = escapeHtml(answer).replace(
            /\[([^\]]+)\]\((https:\/\/(?:player\.)?vimeo\.com\/[^\s)]+)\)/g,
            (m, title, url) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${title}</a>`,
        );
        answerEl.innerHTML = html.split(/\n{2,}/).map((p) => `<p>${p}</p>`).join('');
    }

    async function ask() {
        const question = questionEl.value.trim();
        if (!question) return;
        btn.disabled = true;
        statusEl.textContent = 'A pensar... (com o modelo local pode demorar varios minutos)';
        answerEl.style.display = 'none';

        try {
            const res = await fetch('/explore-answer', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question })
            });
            const data = await res.json();
            if (!res.ok) {
                statusEl.textContent = 'Erro: ' + (data.message || data.error || res.status);
                return;
            }
            renderAnswer(data.answer || '');
            document.getElementById('videos').textContent = JSON.stringify(data.videos || [], null, 2);
            document.getElementById('videosBox').style.display = (data.videos || []).length ? 'block' : 'none';
            answerEl.style.display = 'block';
            statusEl.textContent = '';
        } catch (e) {
            statusEl.textContent = 'Erro: ' + e;
        } finally {
            btn.disabled = false;
        }
    }

    btn.addEventListener('click', ask);
    questionEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) ask();
    });
</script>
</body>
</html>
"""

@app.route('/explore-answer', methods=['GET', 'POST'])
@limiter.limit(EXPLORE_RATE_LIMIT, methods=["POST"])
def explore_answer():
    if request.method == 'GET':
        if os.getenv('ENABLE_EXPLORE_PAGE', '1') != '1':
            abort(404)
        return Response(EXPLORE_ANSWER_PAGE, mimetype='text/html')

    data = _jsonBody()
    question = str((data or {}).get("question") or "").strip()
    if not question:
        return jsonify({"error": "Bad Request", "message": "question is required."}), 400
    if len(question) > MAX_QUESTION_CHARS:
        return jsonify({"error": "Bad Request", "message": "question is too long."}), 400

    history = data.get("history")
    history = history[-2:] if isinstance(history, list) else None

    try:
        result = answerExplorationQuestionWithVideos(question, history=history)
    except ModelBusyError:
        return jsonify({
            "error": "Service Unavailable",
            "message": "O modelo esta ocupado com outra pergunta. Tenta novamente daqui a pouco.",
        }), 503
    except RuntimeError as e:
        logger.error("Exploration answer failed: %s", e)
        return jsonify({
            "error": "Service Unavailable",
            "message": "O modelo esta indisponivel de momento. Tenta novamente mais tarde.",
        }), 503
    # "answer" keeps the markdown text (links as [Titulo](link)); "videos"
    # lists the videos cited in it, in order of first mention, for the
    # frontend to render as cards or embeds.
    return jsonify({"answer": result["answer"], "videos": result["videos"]})

# ---------- answer jobs (used by the frontend) ----------
# An answer takes minutes, so the frontend submits a question, gets a job id
# at once and polls GET /answers/<id>. The interaction is already logged by
# the /query call the frontend sends with the same prompt.

def _cleanHistory(history):
    """[{question, answer}] from the frontend's session, last 2 turns only."""
    if not isinstance(history, list):
        return None
    turns = [
        {"question": str(item["question"])[:MAX_QUESTION_CHARS], "answer": str(item["answer"])[:4000]}
        for item in history[-2:]
        if isinstance(item, dict) and item.get("question") and item.get("answer")
    ]
    return turns or None


@app.route('/answers', methods=['POST'])
@limiter.limit(EXPLORE_RATE_LIMIT)
def submit_answer():
    data = _jsonBody()
    question = str((data or {}).get("question") or "").strip()
    if not question:
        return jsonify({"error": "Bad Request", "message": "question is required."}), 400
    if len(question) > MAX_QUESTION_CHARS:
        return jsonify({"error": "Bad Request", "message": "question is too long."}), 400
    # Sent from a project page: the search already uses that project as
    # context, so tell the model which video the user is looking at.
    model_question = question
    project = db.session.get(Project, data.get("projectId")) if str(data.get("projectId") or "").isdigit() else None
    if project:
        model_question = f'{question}\n(O utilizador esta a ver o video "{project.title}" de {project.author}.)'
    try:
        previous_ids = data.get("previousIds")
        previous_ids = [str(i) for i in previous_ids if isinstance(i, str)] if isinstance(previous_ids, list) else None
        job = answerJobs.submit(question, history=_cleanHistory(data.get("history")),
                                model_question=model_question, previous_ids=previous_ids)
    except answerJobs.QueueFullError:
        return jsonify({
            "error": "Service Unavailable",
            "message": "Ha demasiadas perguntas em espera. Tenta novamente daqui a pouco.",
        }), 503
    return jsonify(job), 202


@app.route('/answers/<job_id>', methods=['GET'])
@limiter.limit("120 per minute")
def get_answer(job_id):
    job = answerJobs.status(job_id)
    if job is None:
        return jsonify({"error": "Not Found", "message": "Esta pergunta ja nao esta disponivel."}), 404
    return jsonify(job)

# ---------- admin routes (need ADMIN_TOKEN) ----------

@app.route('/fetch-csv', methods=['POST'])
@limiter.limit("2 per minute")
def fetch_csv():
    _requireAdmin()
    result = fetchCSV()
    rebuildRag(app)
    return result

@app.route('/user-activity', methods=['GET'])
@limiter.limit("20 per minute")
def get_user_activity():
    _requireAdmin()
    data = [interaction.serialize() for interaction in Interaction.query.order_by(Interaction.id.desc()).all()]
    json_str = json.dumps(data, ensure_ascii=False, indent=2)
    return Response(json_str, mimetype='application/json; charset=utf-8')

@app.route('/clean-interactions', methods=['POST'])
@limiter.limit("20 per minute")
def clean_interactions():
    _requireAdmin()
    return jsonify(cleanInteractions())

@app.route('/')
def home():
    return """
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Geist', 'Segoe UI', system-ui, sans-serif;
            background-color: #080808;
            color: #e0e0e0;
            display: flex;
            align-items: center;
            justify-content: center;
            height: 100vh;
            font-size: 16px;
        }
    </style>
    <body>Lastro Backend is running!</body>
    """

@app.route('/project-count', methods=['GET'])
def get_project_count():
    count = Project.query.count()
    authors = db.session.query(func.count(func.distinct(Project.author))).filter(Project.author != '').scalar()
    municipalities = db.session.query(func.count(func.distinct(Project.municipality))).filter(Project.municipality != '').scalar()
    return jsonify({"project_count": count, "author_count": authors, "municipality_count": municipalities})

# ==================================================
# main
# ==================================================

if __name__ == '__main__':
    # local development only; on the VPS run gunicorn -c gunicorn.conf.py app:app
    debug = os.getenv('FLASK_DEBUG', '0') == '1'
    try:
        app.run(debug=debug, use_reloader=False)
    finally:
        cleanScheduler()