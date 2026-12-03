"""Run with: python -m unittest discover tests"""
import json
import os
import tempfile
import unittest

from app import create_app


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(database_path=os.path.join(self.tmp.name, "test.db"), api_key="")
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    # --- consent ---
    CONSENT = {"device_id": "8f3a21b4c5e67890", "consented": True,
               "consent_time_utc": "2026-10-21T12:00:00Z"}

    def consent(self, body=None, key=None, **overrides):
        body = {**self.CONSENT, **overrides} if body is None else body
        headers = {"Idempotency-Key": key} if key else {}
        return self.client.post("/consent", json=body, headers=headers)

    def consent_rows(self):
        import sqlite3
        conn = sqlite3.connect(self.app.config["DATABASE_PATH"])
        rows = conn.execute(
            "SELECT device_id, consented, consent_time_utc, received_at FROM consent_records ORDER BY id"
        ).fetchall()
        conn.close()
        return rows

    def test_consent_saved(self):
        r = self.consent(key="k1")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json, {"success": True})
        [(device, consented, consent_time, received_at)] = self.consent_rows()
        self.assertEqual((device, consented, consent_time),
                         ("8f3a21b4c5e67890", 1, "2026-10-21T12:00:00+00:00"))
        self.assertTrue(received_at)

    def test_consent_false_saved(self):
        self.assertEqual(self.consent(consented=False).status_code, 200)
        self.assertEqual(self.consent_rows()[0][1], 0)

    def test_consent_time_converted_to_utc(self):
        self.consent(consent_time_utc="2026-10-21T08:00:00-04:00")
        self.assertEqual(self.consent_rows()[0][2], "2026-10-21T12:00:00+00:00")

    def test_consent_extra_fields_ignored(self):
        self.assertEqual(self.consent(new_field="x").status_code, 200)

    def test_consent_missing_fields(self):
        for field in self.CONSENT:
            body = {k: v for k, v in self.CONSENT.items() if k != field}
            self.assertEqual(self.consent(body).status_code, 400, field)
        self.assertEqual(self.consent_rows(), [])

    def test_consent_wrong_types(self):
        for overrides in ({"device_id": ""}, {"device_id": 123}, {"device_id": None},
                          {"consented": "true"}, {"consented": 1}, {"consented": None}):
            self.assertEqual(self.consent(**overrides).status_code, 400, overrides)
        self.assertEqual(self.consent_rows(), [])

    def test_consent_invalid_timestamp(self):
        for ts in ("yesterday", "2026-13-45T12:00:00Z", "2026-10-21T12:00:00", 1700000000, None):
            self.assertEqual(self.consent(consent_time_utc=ts).status_code, 400, ts)
        self.assertEqual(self.consent_rows(), [])

    def test_consent_malformed_json(self):
        for data in ("not json", "", "[]", '"a string"'):
            r = self.client.post("/consent", data=data, content_type="application/json")
            self.assertEqual(r.status_code, 400, data)

    def test_consent_duplicate_idempotency_key(self):
        first = self.consent(key="same")
        second = self.consent(key="same")
        self.assertEqual((first.status_code, first.json), (second.status_code, second.json))
        self.assertEqual(len(self.consent_rows()), 1)

    def test_consent_different_keys_both_saved(self):
        self.consent(key="a")
        self.consent(key="b", consented=False)
        self.assertEqual([row[1] for row in self.consent_rows()], [1, 0])

    def test_consent_repeat_logged_as_error_not_saved(self):
        self.assertEqual(self.consent(key="a").status_code, 200)
        r = self.consent(key="b", consent_time_utc="2026-10-22T12:00:00Z")
        self.assertEqual((r.status_code, r.json), (200, {"success": True}))
        self.assertEqual(len(self.consent_rows()), 1)
        [(key, body)] = self.error_rows()
        self.assertIsNone(key)
        report = json.loads(body)
        self.assertEqual(report["source"], "server")
        self.assertEqual(report["endpoint"], "POST /consent")
        self.assertEqual(report["device_id"], "8f3a21b4c5e67890")
        self.assertEqual(report["idempotency_key"], "b")
        self.assertEqual(json.loads(report["request_body"])["consent_time_utc"], "2026-10-22T12:00:00Z")

    def test_consent_repeat_retried_logs_one_error(self):
        self.consent(key="a")
        self.consent(key="b")
        self.consent(key="b")
        self.assertEqual(len(self.error_rows()), 1)

    def test_consent_other_devices_unaffected(self):
        self.consent()
        self.assertEqual(self.consent(device_id="another").status_code, 200)
        self.assertEqual(len(self.consent_rows()), 2)
        self.assertEqual(self.error_rows(), [])

    def test_consent_failed_request_does_not_use_up_key(self):
        self.assertEqual(self.consent(key="k", consented="yes").status_code, 400)
        self.assertEqual(self.consent(key="k").status_code, 200)
        self.assertEqual(len(self.consent_rows()), 1)

    def test_consent_requires_api_key(self):
        app = create_app(database_path=os.path.join(self.tmp.name, "auth.db"), api_key="secret")
        c = app.test_client()
        self.assertEqual(c.post("/consent", json=self.CONSENT).status_code, 401)
        r = c.post("/consent", json=self.CONSENT, headers={"X-API-Key": "secret"})
        self.assertEqual(r.status_code, 200)

    # --- error ---
    def error_rows(self):
        import sqlite3
        conn = sqlite3.connect(self.app.config["DATABASE_PATH"])
        rows = conn.execute("SELECT idempotency_key, body FROM error_reports ORDER BY id").fetchall()
        conn.close()
        return rows

    def test_error_stores_raw_body(self):
        raw = '{"device_id": "8f3a21b4c5e67890", "endpoint": "POST /reward", "http_status": 400}'
        r = self.client.post("/error", data=raw, content_type="application/json",
                             headers={"Idempotency-Key": "k1"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json, {"success": True})
        self.assertEqual(self.error_rows(), [("k1", raw)])

    def test_error_accepts_anything(self):
        self.assertEqual(self.client.post("/error", data="not json").status_code, 200)
        self.assertEqual(self.client.post("/error").status_code, 200)
        self.assertEqual([b for _, b in self.error_rows()], ["not json", ""])

    def test_error_duplicate_idempotency_key_stored_once(self):
        for _ in range(2):
            r = self.client.post("/error", json={"a": 1}, headers={"Idempotency-Key": "same"})
            self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.error_rows()), 1)

    # --- auth ---
    def test_api_key(self):
        app = create_app(database_path=os.path.join(self.tmp.name, "auth.db"), api_key="secret")
        c = app.test_client()
        self.assertEqual(c.get("/health").status_code, 200)
        self.assertEqual(c.post("/error", data="x").status_code, 401)
        self.assertEqual(c.post("/error", data="x", headers={"X-API-Key": "wrong"}).status_code, 401)
        self.assertEqual(c.post("/error", data="x", headers={"X-API-Key": "secret"}).status_code, 200)

    # --- storage ---
    def test_journal_mode_defaults_to_delete(self):
        from app.db import connect
        conn = connect(self.app.config["DATABASE_PATH"])
        self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "delete")
        self.assertEqual(conn.execute("PRAGMA synchronous").fetchone()[0], 2)  # FULL
        conn.close()

    # --- backup ---
    def test_backup(self):
        import sqlite3
        app = create_app(database_path=os.path.join(self.tmp.name, "b.db"), api_key="secret",
                         admin_key="admin")
        c = app.test_client()
        c.post("/error", data="boom", headers={"X-API-Key": "secret"})
        self.assertEqual(c.get("/admin/backup").status_code, 401)
        self.assertEqual(c.get("/admin/backup", headers={"X-Admin-Key": "wrong"}).status_code, 401)
        r = c.get("/admin/backup", headers={"X-Admin-Key": "admin"})
        self.assertEqual(r.status_code, 200)
        path = os.path.join(self.tmp.name, "downloaded.db")
        with open(path, "wb") as f:
            f.write(r.data)
        r.close()
        conn = sqlite3.connect(path)
        self.assertEqual(conn.execute("SELECT body FROM error_reports").fetchall(), [("boom",)])
        conn.close()

    def test_backup_off_without_admin_key(self):
        self.assertEqual(self.client.get("/admin/backup").status_code, 404)


if __name__ == "__main__":
    unittest.main()
