# gunicorn -c gunicorn.conf.py app:app
#
# One worker process with threads: the RAG state (~1.2-1.5 GB, ~3 min to
# build) and the nightly scheduler live in that one process, so there is no
# duplicated graph, no duplicated 04:00 job and one in-memory rate limiter.
# Threads keep the API responsive while one thread waits on the local model.
import os

bind = os.getenv('GUNICORN_BIND', '127.0.0.1:8000')
workers = int(os.getenv('GUNICORN_WORKERS', '1'))
worker_class = 'gthread'
threads = int(os.getenv('GUNICORN_THREADS', '8'))

# Must exceed the slowest request: a qwen3.8:27b answer took 500-900 s on the
# test GPU (OLLAMA_TIMEOUT_SECONDS defaults to 900). Keep nginx
# proxy_read_timeout at least this high for /explore-answer and /query.
timeout = int(os.getenv('GUNICORN_TIMEOUT', '1000'))
graceful_timeout = 60
keepalive = 5

accesslog = '-'
errorlog = '-'
loglevel = os.getenv('LOG_LEVEL', 'info').lower()
