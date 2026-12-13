"""SQLite storage. One connection per request; schema is created on startup."""
import os
import sqlite3
from contextlib import contextmanager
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

-- Bandit policy settings, one row per policy_version (app/policy.py).
CREATE TABLE IF NOT EXISTS policies (
    policy_version INTEGER PRIMARY KEY,
    config         TEXT NOT NULL,           -- JSON
    created_at     TEXT NOT NULL
);

-- Current bandits: the global one (device_id = '') and one per participant.
CREATE TABLE IF NOT EXISTS bandits (
    device_id      TEXT PRIMARY KEY,        -- '' for the global bandit
    policy_version INTEGER NOT NULL REFERENCES policies(policy_version),
    version        INTEGER NOT NULL,        -- increases on every update
    precision      TEXT NOT NULL,           -- JSON, p rows of p numbers (Lambda)
    eta            TEXT NOT NULL,           -- JSON, p numbers (Lambda * mu)
    updated_at     TEXT NOT NULL
);

-- The study log (CONTRACT.md, Study Log): one row per context_id, from
-- /decision, /reward or /bandit/sync.
CREATE TABLE IF NOT EXISTS observations (
    context_id          TEXT PRIMARY KEY,
    device_id           TEXT NOT NULL,
    task_id             INTEGER NOT NULL,
    -- context
    timestamp           INTEGER NOT NULL,   -- epoch ms, from the phone
    app_type            TEXT NOT NULL,
    continuous_duration INTEGER NOT NULL,
    focused_task        INTEGER NOT NULL,
    switch_count        INTEGER NOT NULL,
    -- decision
    source              TEXT NOT NULL,      -- 'backend' or 'local'
    notify              INTEGER NOT NULL,
    probability         REAL NOT NULL,
    policy_version      INTEGER,
    global_version      INTEGER,
    participant_version INTEGER,
    backend_decision_delivered INTEGER,     -- 1/0 for backend decisions, NULL for local ones
    notification_shown  INTEGER,            -- NULL if unknown
    decision_received_at TEXT NOT NULL,
    decision_endpoint   TEXT NOT NULL,      -- '/decision' or '/bandit/sync'
    -- reward
    screen_locked       INTEGER,
    app_closed          INTEGER,
    time_to_close       INTEGER,
    window_started_at   INTEGER,            -- epoch ms
    window_recovered    INTEGER,
    reward_value        REAL,               -- R
    reward_received_at  TEXT,
    reward_endpoint     TEXT,               -- '/reward' or '/bandit/sync'
    reward_applied_at   TEXT,               -- set once: a reward is applied at most once
    global_version_after      INTEGER,      -- bandit versions the reward produced
    participant_version_after INTEGER
);
CREATE INDEX IF NOT EXISTS idx_observations_device ON observations(device_id);

-- POST /task: one row per completed task (CONTRACT.md, *Record a Completed Task*).
CREATE TABLE IF NOT EXISTS tasks (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id            TEXT NOT NULL,
    task_id              INTEGER NOT NULL,   -- the task's number on the phone
    task_name            TEXT NOT NULL,      -- as the participant typed it
    focused_task         INTEGER NOT NULL,   -- 1/0
    started_at           INTEGER NOT NULL,   -- epoch ms, from the phone
    completed_at         INTEGER NOT NULL,   -- epoch ms, from the phone
    duration_sec         INTEGER NOT NULL,   -- (completed_at - started_at) / 1000, rounded down
    app_category_seconds TEXT NOT NULL,      -- JSON object: category name -> seconds in front
    received_at          TEXT NOT NULL       -- server time (UTC)
);
-- task_id restarts at 1 if the app is reinstalled, so a task is identified by its start too.
CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_device_task
    ON tasks(device_id, task_id, started_at);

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



@contextmanager
def write_transaction(conn: sqlite3.Connection):
    """Run a block as one transaction that holds the database's write lock from the start.

    SQLite has no row locks, so BEGIN IMMEDIATE stands in for SELECT ... FOR UPDATE:
    no other request can write until this one commits, so reads inside the block
    can't go stale before the writes that depend on them. Commits on success,
    rolls back on any exception.
    """
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.rollback()
        raise
    else:
        conn.commit()
