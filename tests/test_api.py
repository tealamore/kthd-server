"""Run with: python -m unittest discover tests"""
import os
import tempfile
import unittest
from collections import Counter

from app import create_app, policy


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(database_path=os.path.join(self.tmp.name, "test.db"), api_key="")
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def consent(self, pid="p1", consented=True):
        return self.client.post("/consent", json={
            "participant_id": pid, "consented": consented, "consent_version": "v1.0",
            "occurred_at": "2026-10-21T09:00:00-04:00",
        })

    def opportunity(self, pid="p1", **kw):
        body = {"participant_id": pid, "context": {"steps_last_hour": 120, "location": "home"}, **kw}
        return self.client.post("/opportunity", json=body)

    # --- consent ---
    def test_consent_saved(self):
        r = self.consent()
        self.assertEqual(r.status_code, 201)
        self.assertTrue(r.json["consented"])
        self.assertIn("consent_id", r.json)

    def test_consent_validation(self):
        r = self.client.post("/consent", json={"participant_id": "p1"})
        self.assertEqual(r.status_code, 422)
        r = self.client.post("/consent", data="not json", content_type="application/json")
        self.assertEqual(r.status_code, 400)

    # --- opportunity ---
    def test_opportunity_requires_consent(self):
        self.assertEqual(self.opportunity().status_code, 403)

    def test_withdrawn_consent_blocks(self):
        self.consent(consented=True)
        self.consent(consented=False)
        self.assertEqual(self.opportunity().status_code, 403)

    def test_opportunity_returns_arm_and_probability(self):
        self.consent()
        r = self.opportunity(occurred_at="2026-10-21T10:00:00Z")
        self.assertEqual(r.status_code, 201)
        self.assertIn(r.json["arm"], policy.ARMS)
        self.assertEqual(r.json["probability"], policy.ARMS[r.json["arm"]])
        self.assertTrue(r.json["available"])

    def test_unavailable_gets_control_with_prob_1(self):
        self.consent()
        r = self.opportunity(available=False)
        self.assertEqual(r.json["arm"], policy.CONTROL_ARM)
        self.assertEqual(r.json["probability"], 1.0)

    def test_retry_with_client_decision_id_is_idempotent(self):
        self.consent()
        first = self.opportunity(client_decision_id="abc")
        second = self.opportunity(client_decision_id="abc")
        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.json["decision_id"], second.json["decision_id"])
        self.assertEqual(first.json["arm"], second.json["arm"])

    def test_randomization_is_roughly_balanced(self):
        self.consent()
        arms = Counter(self.opportunity().json["arm"] for _ in range(400))
        for arm in policy.ARMS:
            self.assertGreater(arms[arm], 120, arms)

    # --- reward ---
    def test_reward_for_every_arm(self):
        self.consent()
        seen = set()
        for _ in range(50):
            d = self.opportunity().json
            r = self.client.post("/reward", json={"decision_id": d["decision_id"], "reward": 0.0})
            self.assertEqual(r.status_code, 201)
            self.assertEqual(r.json["arm"], d["arm"])
            seen.add(d["arm"])
        self.assertEqual(seen, set(policy.ARMS))

    def test_reward_unknown_decision(self):
        r = self.client.post("/reward", json={"decision_id": "nope", "reward": 1})
        self.assertEqual(r.status_code, 404)

    def test_duplicate_reward_rejected(self):
        self.consent()
        d = self.opportunity().json
        self.client.post("/reward", json={"decision_id": d["decision_id"], "reward": 1})
        r = self.client.post("/reward", json={"decision_id": d["decision_id"], "reward": 2})
        self.assertEqual(r.status_code, 409)

    def test_reward_rejects_nan(self):
        self.consent()
        d = self.opportunity().json
        r = self.client.post("/reward", data='{"decision_id": "%s", "reward": NaN}' % d["decision_id"],
                             content_type="application/json")
        self.assertEqual(r.status_code, 422)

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
        body = {"participant_id": "p1", "consented": True, "consent_version": "v1"}
        self.assertEqual(c.post("/consent", json=body).status_code, 401)
        self.assertEqual(c.post("/consent", json=body, headers={"X-API-Key": "wrong"}).status_code, 401)
        self.assertEqual(c.post("/consent", json=body, headers={"X-API-Key": "secret"}).status_code, 201)
        self.assertEqual(c.post("/error", data="x").status_code, 401)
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
