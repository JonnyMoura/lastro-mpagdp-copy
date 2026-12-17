'''
/utilities/scheduler/setup.py
-> scheduler setup
'''

import os

from apscheduler.schedulers.background import BackgroundScheduler

from database.fetchData import fetchCSV
from ai.rag.setup import rebuildRag

# ==================================================
# global vars
# ==================================================

scheduler = BackgroundScheduler()

# ==================================================
# methods
# ==================================================

def jobToAppContext(app,jobFunction):
    with app.app_context():
        try:
            result = jobFunction()
            print(f"Scheduled CSV fetch completed.")
        except Exception as e:
            print(f"Error in scheduled CSV fetch: {e}")

def fetchCSVAndRebuildRag(app):
    try:
        fetchCSV()
    finally:
        # rebuild even if the refresh failed half-way: rows it did commit
        # must not stay invisible to the RAG until the next restart
        rebuildRag(app)

# ==================================================
# init and clean methods
# ==================================================

def initScheduler(app):
    # Only one process may run the nightly refresh (it writes SQLite and
    # rebuilds the RAG). With several gunicorn workers or a separate cron
    # job, set RUN_SCHEDULER=0 on every process except one.
    if os.getenv('RUN_SCHEDULER', '1') != '1':
        print("[Scheduler] disabled (RUN_SCHEDULER != 1)")
        return

    # fetch data from CSV, then rebuild the RAG knowledge graph from the refreshed data
    scheduler.add_job(
        func=lambda: jobToAppContext(app, lambda: fetchCSVAndRebuildRag(app)),
        trigger='cron',
        hour=4, minute=0,
        timezone='Europe/Lisbon',
        id='fetchCSV_job',
        name='Fetch CSV Data',
        replace_existing=True
    )

    scheduler.start()

def cleanScheduler():
    if scheduler.running:
        scheduler.shutdown(wait=True)