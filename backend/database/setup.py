'''
/database/setup.py
-> database setup
'''

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import text
from sqlalchemy.pool import QueuePool
import sqlite3
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ==================================================
# global vars
# ==================================================

db = SQLAlchemy()

dbName = 'lastro.db'
# DATABASE_PATH lets the VPS keep the live database outside the git checkout
# (e.g. /var/lib/lastro/lastro.db) so deploys never overwrite production data.
dbPath = os.path.abspath(os.getenv(
    'DATABASE_PATH',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), dbName),
))

# Guard rails for SQL that does not come from trusted code (LLM output).
SQL_TIMEOUT_SECONDS = float(os.getenv('SQL_TIMEOUT_SECONDS', '5'))
_READ_ONLY_TABLES = {'projects'}

# ==================================================
# initialize and config on app context
# ==================================================

def initDatabase(app):

        app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{dbPath}'
        app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

        # db pooling protection
        app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
            'poolclass': QueuePool,
            'pool_size': 20,
            'max_overflow': 10,
            'pool_recycle': 3600,
            'pool_pre_ping': True,
            'connect_args': {
                'check_same_thread': False,
                'timeout': 5,
                'uri': True
            }
        }

        db.init_app(app)

        with app.app_context():
            db.create_all()
            _ensure_project_columns()

            from database.models import Project
            from database.fetchData import fetchCSV

            if Project.query.count() == 0:
                fetchCSV()

# ==================================================
# other methods
# ==================================================

def _ensure_project_columns():
    """
    db.create_all() only creates missing tables, not missing columns on an
    already-existing SQLite table. DEFAULT '' makes SQLite backfill existing
    rows with '' instead of NULL, matching history/other_info/biographies.
    Idempotent: safe to call on every startup.
    """
    required_columns = {
        'audio_transcription': "TEXT DEFAULT ''",
        'visual_description':  "TEXT DEFAULT ''",
    }
    with db.engine.connect() as conn:
        existing = {row[1] for row in conn.execute(text("PRAGMA table_info(projects)"))}
        for col_name, col_def in required_columns.items():
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE projects ADD COLUMN {col_name} {col_def}"))
                print(f"[DB] Added missing column: projects.{col_name}")
        conn.commit()

def getConnection():
    conn = sqlite3.connect(dbPath)
    conn.row_factory = sqlite3.Row
    return conn

def _readOnlyAuthorizer(action, arg1, arg2, dbname, source):
    """sqlite3 authorizer: allow only SELECTs that read the projects table.
    Blocks reads of userActivity/sqlite_master, PRAGMA, ATTACH, writes, DDL."""
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if arg1 in _READ_ONLY_TABLES else sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def getReadOnlyConnection():
    uri = Path(dbPath).as_uri() + '?mode=ro'
    conn = sqlite3.connect(uri, uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.set_authorizer(_readOnlyAuthorizer)
    return conn


def executeQueriesSQL(queries):
    """
    Runs read-only SELECTs against the projects table. Each item is either a
    SQL string or a (sql, params) tuple with '?' placeholders. The connection
    is opened read-only with an authorizer, so even LLM-generated SQL can only
    read projects, and a progress handler aborts statements that run too long.
    """
    conn = getReadOnlyConnection()
    results = []

    try:
        c = conn.cursor()

        for item in queries:
            if isinstance(item, (tuple, list)):
                sql, params = item[0], tuple(item[1])
            else:
                sql, params = item, ()
            deadline = time.monotonic() + SQL_TIMEOUT_SECONDS
            conn.set_progress_handler(
                lambda: 1 if time.monotonic() > deadline else 0, 10000,
            )
            c.execute(sql.strip(), params)
            columns = [desc[0] for desc in c.description]
            rows = [dict(zip(columns, row)) for row in c.fetchall()]
            results.append(rows)
        return results
    finally:
        conn.close()

def recordInteraction(data,result):
    if data.get("cookieConsent"):
        from database.models import Interaction

        newInteraction = Interaction(
            userInput=str(data.get("currentPrompt", ""))[:512],
            userPublicIP=str(data.get("userIp", ""))[:32],
            modelOutput=str(result)[:512])

        db.session.add(newInteraction)
        db.session.commit()

        return newInteraction.id

def cleanInteractions():
    from database.models import Interaction
    
    count = Interaction.query.count()
    
    if count == 0:
        return {"status": "success", "message": "No interactions to delete. Database is already clean.", "deleted": 0}

    try:
        Interaction.query.delete()
        db.session.commit()
        return {"status": "success", "message": "All interactions deleted successfully", "deleted": count}
    except Exception as e:
        db.session.rollback()
        return {"status": "error", "message": f"Error deleting interactions: {e}", "deleted": 0}