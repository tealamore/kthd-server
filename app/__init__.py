"""KTHD backend. Endpoints are specified in CONTRACT.md."""
import functools
import hmac
import io
import json
import logging
import os
import sqlite3
import tempfile

from flask import Flask, jsonify, make_response, request, send_file
from pydantic import ValidationError

from .db import close_db, get_db, init_db, now_utc
from .schemas import ConsentIn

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

    def parse(model):
        """Validate the JSON body against `model`. Returns (body, None) or (None, 400 response)."""
        try:
            return model.model_validate_json(request.get_data()), None
        except ValidationError as e:
            details = json.loads(e.json(include_url=False, include_input=False))
            return None, error(400, "Invalid request body", details=details)

    def idempotent(view):
        """Process each Idempotency-Key at most once (CONTRACT.md, Delivery & Retry Semantics).

        A repeated key gets the stored response back without running the view.
        The view must not commit: its writes and the stored response are
        committed together, so a request is either fully recorded or not at all.
        """
        @functools.wraps(view)
        def wrapper(*args, **kwargs):
            key = request.headers.get("Idempotency-Key") or None
            db = get_db()

            def stored_response():
                row = db.execute(
                    "SELECT status, response FROM idempotency_keys WHERE key = ?", (key,)
                ).fetchone()
                if row is None:
                    return None
                return app.response_class(row["response"], status=row["status"],
                                          mimetype="application/json")

            # Seen this key before? Send back the response we gave the first time.
            if key and (stored := stored_response()):
                return stored

            # Run the endpoint itself (e.g. post_consent). Its writes aren't committed yet.
            resp = make_response(view(*args, **kwargs))
            if not 200 <= resp.status_code < 300:
                # It failed: undo its writes and don't remember the key, so a retry can succeed.
                db.rollback()
                return resp
            # It succeeded: save the response under the key and commit both together.
            try:
                if key:
                    db.execute(
                        """INSERT INTO idempotency_keys (key, endpoint, status, response, created_at)
                           VALUES (?, ?, ?, ?, ?)""",
                        (key, request.path, resp.status_code, resp.get_data(as_text=True), now_utc()),
                    )
                db.commit()
            except sqlite3.IntegrityError:
                # A retry with the same key finished first. Undo ours and answer like it did.
                db.rollback()
                if key and (stored := stored_response()):
                    return stored
                raise
            return resp
        return wrapper

    def record_error(db, body: str, idempotency_key: str | None = None) -> bool:
        """Save an error report and log it. Doesn't commit. False if the key was already saved."""
        cur = db.execute(
            "INSERT OR IGNORE INTO error_reports (idempotency_key, body, received_at) VALUES (?, ?, ?)",
            (idempotency_key, body, now_utc()),
        )
        if cur.rowcount:
            log.error("Error report: %s", body)
        return bool(cur.rowcount)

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

    @app.post("/consent")
    @idempotent
    def post_consent():
        body, err = parse(ConsentIn)
        if err:
            return err
        db = get_db()
        cur = db.execute(
            """INSERT OR IGNORE INTO consent_records (device_id, consented, consent_time_utc, received_at)
               VALUES (?, ?, ?, ?)""",
            (body.device_id, int(body.consented), body.consent_time_utc.isoformat(), now_utc()),
        )
        if cur.rowcount == 0:
            # The device already has a consent (unique index). Don't save it again; report it.
            record_error(db, json.dumps({
                "source": "server",
                "endpoint": "POST /consent",
                "error": "Device has already consented; consent not saved again",
                "device_id": body.device_id,
                "idempotency_key": request.headers.get("Idempotency-Key"),
                "request_body": request.get_data(as_text=True),
            }))
        return jsonify({"success": True}), 200

    @app.post("/error")
    def post_error():
        # Stored as-is: no checks on keys or structure.
        db = get_db()
        record_error(db, request.get_data(as_text=True), request.headers.get("Idempotency-Key") or None)
        db.commit()
        return jsonify({"success": True}), 200

    return app
