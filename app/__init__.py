"""KTHD backend. Endpoints are specified in CONTRACT.md."""
import functools
import hmac
import io
import json
import logging
import os
import random
import sqlite3
import tempfile

from flask import Flask, jsonify, make_response, request, send_file
from pydantic import ValidationError

from . import bandit, bandit_store
from .bandit import Policy
from .db import close_db, connect, get_db, init_db, now_utc, write_transaction
from .schemas import BanditSyncIn, ConsentIn, DecisionIn, DeleteParticipantIn, RewardIn, TaskIn

log = logging.getLogger(__name__)


def create_app(database_path: str | None = None, api_key: str | None = None,
               admin_key: str | None = None, policy: Policy | None = None) -> Flask:
    app = Flask(__name__)
    app.config["DATABASE_PATH"] = database_path or os.environ.get("DATABASE_PATH", "data/jitai.db")
    app.config["API_KEY"] = api_key if api_key is not None else os.environ.get("JITAI_API_KEY", "")
    app.config["ADMIN_KEY"] = admin_key if admin_key is not None else os.environ.get("ADMIN_KEY", "")
    # Largest request body accepted; bigger ones get 413. A sync with thousands of
    # observations is well under 1 MiB.
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", 1024 * 1024))

    init_db(app.config["DATABASE_PATH"])
    app.config["POLICY"] = policy or bandit_store.configured_policy()
    conn = connect(app.config["DATABASE_PATH"])
    try:
        bandit_store.setup(conn, app.config["POLICY"])
    finally:
        conn.close()
    rng = random.SystemRandom()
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

    @app.post("/decision")
    def post_decision():
        body, err = parse(DecisionIn)
        if err:
            return err
        db = get_db()
        if stored := stored_decision(db, body.context_id):
            return stored  # defensive: the phone never resends a /decision

        policy = app.config["POLICY"]
        global_ = bandit_store.get_bandit(db, policy, bandit_store.GLOBAL)
        participant = bandit_store.get_bandit(db, policy, body.device_id)
        s = bandit.encode(policy, body.app_type, body.focused_task)
        probability = bandit.probability(policy, s, global_, participant)
        notify = rng.random() < probability

        # Log the decision before answering, so the phone never acts on one we didn't record.
        try:
            db.execute(
                """INSERT INTO observations
                   (context_id, device_id, task_id, timestamp, app_type, continuous_duration,
                    focused_task, switch_count, source, notify, probability, policy_version,
                    global_version, participant_version, backend_decision_delivered,
                    decision_received_at, decision_endpoint)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'backend', ?, ?, ?, ?, ?, 1, ?, '/decision')""",
                (body.context_id, body.device_id, body.task_id, body.timestamp, body.app_type,
                 body.continuous_duration, int(body.focused_task), body.switch_count, int(notify),
                 probability, policy.version, global_.version,
                 participant.version if participant else None, now_utc()),
            )
            db.commit()
        except sqlite3.IntegrityError:
            db.rollback()  # the same context_id arrived twice at once; answer like the first
            if stored := stored_decision(db, body.context_id):
                return stored
            raise
        return jsonify({
            "notify": notify,
            "probability": probability,
            "global_version": global_.version,
            "participant_version": participant.version if participant else None,
            "policy_version": policy.version,
        }), 200

    @app.post("/reward")
    def post_reward():
        # De-duplicated by context_id, not Idempotency-Key: if the phone timed out after we
        # applied this, the same reward comes back through /bandit/sync under another key.
        body, err = parse(RewardIn)
        if err:
            return err
        db = get_db()
        with write_transaction(db):
            row = db.execute("SELECT * FROM observations WHERE context_id = ?",
                             (body.context_id,)).fetchone()
            if row is None or row["device_id"] != body.device_id:
                # The phone applies it locally and sends it through /bandit/sync instead.
                return error(404, "Unknown context_id")
            if row["reward_applied_at"] is None:
                bandit_store.apply_reward(db, app.config["POLICY"], row, body, "/reward")
                if row["notification_shown"] is None:
                    db.execute("UPDATE observations SET notification_shown = ? WHERE context_id = ?",
                               (None if body.notification_shown is None else int(body.notification_shown),
                                body.context_id))
        return jsonify({"success": True}), 200

    @app.post("/bandit/sync")
    def post_bandit_sync():
        """Learn from the phone's pending observations, then return the current bandits.

        De-duplicated by context_id (CONTRACT.md, /bandit/sync, Backend processing): each
        context's reward is applied at most once, whichever endpoint delivers it.
        """
        body, err = parse(BanditSyncIn)
        if err:
            return err
        db = get_db()
        policy = app.config["POLICY"]
        skipped = 0
        with write_transaction(db):
            for obs in body.observations:
                row = db.execute("SELECT * FROM observations WHERE context_id = ?",
                                 (obs.context_id,)).fetchone()
                if row is not None and row["device_id"] != body.device_id:
                    skipped += 1  # another device's context; never let one device change it
                    continue
                d = obs.decision
                shown = None if d.notification_shown is None else int(d.notification_shown)
                if row is None:
                    db.execute(
                        """INSERT INTO observations
                           (context_id, device_id, task_id, timestamp, app_type, continuous_duration,
                            focused_task, switch_count, source, notify, probability, policy_version,
                            global_version, participant_version, backend_decision_delivered,
                            notification_shown, decision_received_at, decision_endpoint)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '/bandit/sync')""",
                        (obs.context_id, body.device_id, obs.task_id, obs.timestamp, obs.app_type,
                         obs.continuous_duration, int(obs.focused_task), obs.switch_count, d.source,
                         int(d.notify), d.probability, d.policy_version, d.global_version,
                         d.participant_version, 1 if d.source == "backend" else None, shown,
                         now_utc()),
                    )
                elif row["source"] == "backend" and d.source == "local":
                    # The phone never saw our decision and decided itself; its decision stands.
                    db.execute(
                        """UPDATE observations SET source = 'local', notify = ?, probability = ?,
                               policy_version = ?, global_version = ?, participant_version = ?,
                               backend_decision_delivered = 0,
                               notification_shown = COALESCE(notification_shown, ?),
                               decision_received_at = ?, decision_endpoint = '/bandit/sync'
                           WHERE context_id = ? AND reward_applied_at IS NULL""",
                        (int(d.notify), d.probability, d.policy_version, d.global_version,
                         d.participant_version, shown, now_utc(), obs.context_id),
                    )
                elif row["notification_shown"] is None and shown is not None:
                    db.execute("UPDATE observations SET notification_shown = ? WHERE context_id = ?",
                               (shown, obs.context_id))
                if obs.reward is not None:
                    row = db.execute("SELECT * FROM observations WHERE context_id = ?",
                                     (obs.context_id,)).fetchone()
                    if row["reward_applied_at"] is None:
                        bandit_store.apply_reward(db, policy, row, obs.reward, "/bandit/sync")
        if skipped:
            log.warning("/bandit/sync from %s skipped %d observation(s) of another device",
                        body.device_id, skipped)
        global_ = bandit_store.get_bandit(db, policy, bandit_store.GLOBAL)
        participant = bandit_store.get_bandit(db, policy, body.device_id)
        return jsonify({
            "policy": policy.wire(),
            "global": {"version": global_.version, "precision": global_.precision,
                       "eta": global_.eta},
            "participant": None if participant is None else {
                "version": participant.version, "precision": participant.precision,
                "eta": participant.eta},
        }), 200

    def stored_decision(db, context_id: str):
        row = db.execute(
            """SELECT notify, probability, global_version, participant_version, policy_version
               FROM observations WHERE context_id = ?""", (context_id,),
        ).fetchone()
        if row is None:
            return None
        return jsonify({
            "notify": bool(row["notify"]),
            "probability": row["probability"],
            "global_version": row["global_version"],
            "participant_version": row["participant_version"],
            "policy_version": row["policy_version"],
        }), 200

    @app.post("/task")
    @idempotent
    def post_task():
        """Record a completed task. A repeat of the same task (device, task_id, start) is ignored."""
        body, err = parse(TaskIn)
        if err:
            return err
        db = get_db()
        db.execute(
            """INSERT OR IGNORE INTO tasks (device_id, task_id, task_name, focused_task, started_at,
                                            completed_at, duration_sec, app_category_seconds,
                                            received_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (body.device_id, body.task_id, body.task_name, int(body.focused_task), body.started_at, body.completed_at,
             (body.completed_at - body.started_at) // 1000,
             json.dumps(body.app_category_seconds, sort_keys=True), now_utc()),
        )
        return jsonify({"success": True}), 200

    @app.post("/participant/delete")
    @idempotent
    def post_participant_delete():
        """Delete everything stored for a device, in one transaction (@idempotent commits it).

        The global bandit keeps the rewards it already learned (CONTRACT.md). This request's
        own Idempotency-Key record is saved after the deletes, so a retry is still answered.
        """
        body, err = parse(DeleteParticipantIn)
        if err:
            return err
        db = get_db()
        device_id = body.device_id
        deleted = {
            "consent_records": db.execute(
                "DELETE FROM consent_records WHERE device_id = ?", (device_id,)).rowcount,
            "observations": db.execute(
                "DELETE FROM observations WHERE device_id = ?", (device_id,)).rowcount,
            "tasks": db.execute(
                "DELETE FROM tasks WHERE device_id = ?", (device_id,)).rowcount,
            "bandits": db.execute(
                "DELETE FROM bandits WHERE device_id = ?", (device_id,)).rowcount
            if device_id != bandit_store.GLOBAL else 0,
            # Error reports are stored as raw text: match the top-level device_id, and also
            # any report that mentions the ID anywhere (e.g. a body that isn't valid JSON).
            "error_reports": db.execute(
                """DELETE FROM error_reports
                   WHERE (json_valid(body) AND json_extract(body, '$.device_id') = ?)
                      OR (length(?) >= 8 AND instr(body, ?) > 0)""",
                (device_id, device_id, device_id)).rowcount,
        }
        log.info("Participant data deleted: %s", deleted)
        return jsonify({"success": True}), 200

    @app.post("/error")
    def post_error():
        # Stored as-is: no checks on keys or structure.
        db = get_db()
        record_error(db, request.get_data(as_text=True), request.headers.get("Idempotency-Key") or None)
        db.commit()
        return jsonify({"success": True}), 200

    return app
