"""SQLite storage. One connection per request; schema is created on startup."""
import os
import sqlite3
from datetime import datetime, timezone

from flask import g, current_app

SCHEMA = """
-- POST /error reports from the app, stored exactly as received (no validation).
CREATE TABLE IF NOT EXISTS error_reports (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT UNIQUE,               -- Idempotency-Key header, so retries aren't stored twice
    body            TEXT NOT NULL,             -- raw request body
    received_at     TEXT NOT NULL              -- server time (UTC)
);
"""


def db_path() -> str:
    return current_app.config["DATABASE_PATH"]


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # DELETE is safe on network disks like PythonAnywhere's; WAL only on a local disk.
    mode = os.environ.get("SQLITE_JOURNAL_MODE", "DELETE").upper()
    if mode not in ("DELETE", "WAL"):
        raise ValueError(f"SQLITE_JOURNAL_MODE must be DELETE or WAL, not {mode!r}")
    conn.execute(f"PRAGMA journal_mode = {mode}")
    # Wait for every write to reach the disk before reporting success,
    # so a crash or restart can't lose data the app was told was saved.
    conn.execute("PRAGMA synchronous = FULL")
    return conn


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = connect(db_path())
    return g.db


def close_db(_exc=None):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()

