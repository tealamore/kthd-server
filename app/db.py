"""SQLite storage. One connection per request; schema is created on startup."""
import os
import sqlite3
from datetime import datetime, timezone

from flask import g, current_app

SCHEMA = """
-- Responses already sent for an Idempotency-Key, so a retried request gets
-- the same answer without being processed twice. Only 2xx responses are kept.
CREATE TABLE IF NOT EXISTS idempotency_keys (
    key          TEXT PRIMARY KEY,
    endpoint     TEXT NOT NULL,
    status       INTEGER NOT NULL,
    response     TEXT NOT NULL,             -- response body (JSON)
    created_at   TEXT NOT NULL              -- server time (UTC)
);

-- POST /consent. One row per consent; a device's repeat consents aren't saved.
CREATE TABLE IF NOT EXISTS consent_records (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id        TEXT NOT NULL,
    consented        INTEGER NOT NULL,      -- 1 = true, 0 = false
    consent_time_utc TEXT NOT NULL,         -- client-reported time, ISO 8601 UTC
    received_at      TEXT NOT NULL          -- server time (UTC)
);
CREATE INDEX IF NOT EXISTS idx_consent_records_device ON consent_records(device_id);
-- At most one "consented: true" per device. Repeats are logged to error_reports instead.
CREATE UNIQUE INDEX IF NOT EXISTS idx_consent_records_one_consent
    ON consent_records(device_id) WHERE consented = 1;

-- POST /error reports from the app, stored exactly as received (no validation),
-- plus server-side reports (JSON with "source": "server").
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

