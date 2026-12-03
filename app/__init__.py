"""KTHD backend. Endpoints are specified in CONTRACT.md."""
import hmac
import io
import logging
import os
import sqlite3
import tempfile

from flask import Flask, jsonify, request, send_file

from .db import close_db, get_db, init_db, now_utc

log = logging.getLogger(__name__)


def create_app(database_path: str | None = None, api_key: str | None = None,
               admin_key: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["DATABASE_PATH"] = database_path or os.environ.get("DATABASE_PATH", "data/jitai.db")
    app.config["API_KEY"] = api_key if api_key is not None else os.environ.get("JITAI_API_KEY", "")
    app.config["ADMIN_KEY"] = admin_key if admin_key is not None else os.environ.get("ADMIN_KEY", "")

    init_db(app.config["DATABASE_PATH"])
    app.teardown_appcontext(close_db)

    # ---------- helpers ----------

    def error(status: int, message: str, **extra):
        return jsonify({"error": message, **extra}), status

    @app.before_request
    def check_api_key():
        key = app.config["API_KEY"]
        if not key or request.path == "/health" or request.path.startswith("/admin/"):
            return None
        given = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(given.encode(), key.encode()):
            return error(401, "Missing or invalid X-API-Key header")
        return None

    # ---------- endpoints ----------

    @app.get("/health")
    def health():
        get_db().execute("SELECT 1").fetchone()
        return jsonify({"status": "ok"})

    @app.get("/admin/backup")
    def admin_backup():
        key = app.config["ADMIN_KEY"]
        if not key:
            return error(404, "Not found")
        given = request.headers.get("X-Admin-Key", "")
        if not hmac.compare_digest(given.encode(), key.encode()):
            return error(401, "Missing or invalid X-Admin-Key header")
        # SQLite's backup API gives a consistent copy even while requests are writing.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "backup.db")
            dest = sqlite3.connect(path)
            try:
                get_db().backup(dest)
            finally:
                dest.close()
            with open(path, "rb") as f:
                data = io.BytesIO(f.read())
        stamp = now_utc()[:19].replace(":", "-")
        return send_file(data, as_attachment=True, download_name=f"backup-{stamp}.db",
                         mimetype="application/octet-stream")

    @app.post("/error")
    def post_error():
        # Stored as-is: no checks on keys or structure.
        body = request.get_data(as_text=True)
        key = request.headers.get("Idempotency-Key") or None
        db = get_db()
        cur = db.execute(
            "INSERT OR IGNORE INTO error_reports (idempotency_key, body, received_at) VALUES (?, ?, ?)",
            (key, body, now_utc()),
        )
        db.commit()
        if cur.rowcount:  # not a retry of a report we already have
            log.error("Error report from app: %s", body)
        return jsonify({"success": True}), 200

    return app
