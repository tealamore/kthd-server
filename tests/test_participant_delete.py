"""POST /participant/delete (CONTRACT.md, `/participant/delete`)."""
import json
import sqlite3
import unittest

from app import create_app

from test_bandit import EXAMPLE, BanditApiTest


class DeleteParticipantTest(BanditApiTest):
    DEVICE = BanditApiTest.CONTEXT["device_id"]

    def count(self, table, device_id=None):
        conn = sqlite3.connect(self.path)
        if device_id is None:
            n = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        else:
            n = conn.execute(f"SELECT count(*) FROM {table} WHERE device_id = ?", (device_id,)).fetchone()[0]
        conn.close()
        return n

    def populate(self, c, device_id):
        """Give a device data in every table: consent, two observations, a task, a bandit, error reports."""
        c.post("/consent", json={"device_id": device_id, "consented": True,
                                 "consent_time_utc": "2026-10-21T12:00:00Z"})
        c.post("/consent", json={"device_id": device_id, "consented": True,  # repeat -> server report
                                 "consent_time_utc": "2026-10-22T12:00:00Z"})
        for n in range(2):
            self.decide(c, draw=0.0, context_id=f"{device_id}-ctx{n}", device_id=device_id)
            self.reward(c, context_id=f"{device_id}-ctx{n}", device_id=device_id)
        c.post("/task", json={"device_id": device_id, "task_id": 1, "task_name": "Essay",
                              "focused_task": True,
                              "started_at": 1700000000000, "completed_at": 1700000600000,
                              "app_category_seconds": {"SOCIAL": 300}})
        c.post("/error", json={"device_id": device_id, "request_type": "REWARD",
                               "request_body": "{}"}, headers={"Idempotency-Key": f"{device_id}-e1"})
        c.post("/error", data=f"not json, mentions {device_id}",
               headers={"Idempotency-Key": f"{device_id}-e2"})

    def delete(self, c, device_id=None, key=None):
        headers = {"Idempotency-Key": key} if key else {}
        return c.post("/participant/delete", json={"device_id": device_id or self.DEVICE}, headers=headers)

    def test_deletes_device_data_in_every_table(self):
        c = self.app()
        other = "0000aaaa1111bbbb"
        self.populate(c, self.DEVICE)
        self.populate(c, other)
        global_before = self.bandit()
        self.assertEqual(self.count("error_reports"), 6)

        r = self.delete(c, key="del-1")
        self.assertEqual((r.status_code, r.json), (200, {"success": True}))
        for table in ("consent_records", "observations", "tasks", "bandits"):
            self.assertEqual(self.count(table, self.DEVICE), 0, table)
            self.assertGreater(self.count(table, other), 0, table)
        self.assertEqual(self.count("error_reports"), 3)  # only the other device's are left
        # The global bandit keeps what it learned.
        self.assertEqual(self.bandit().version, global_before.version)
        self.assertEqual(self.bandit().eta, global_before.eta)

    def error_bodies(self):
        conn = sqlite3.connect(self.path)
        rows = [r[0] for r in conn.execute("SELECT body FROM error_reports ORDER BY id")]
        conn.close()
        return rows

    def send_error(self, c, key, **kwargs):
        r = c.post("/error", headers={"Idempotency-Key": key}, **kwargs)
        self.assertEqual(r.status_code, 200)

    def test_deletes_only_this_devices_error_reports(self):
        c = self.app()
        other = "0000aaaa1111bbbb"
        # Each kind of report that names this device, and two that don't.
        self.send_error(c, "top", json={"device_id": self.DEVICE, "request_type": "REWARD"})
        self.send_error(c, "nested", json={"device_id": "unknown", "request_type": "CONSENT",
                                           "request_body": json.dumps({"device_id": self.DEVICE})})
        self.send_error(c, "text", data=f"crash while sending for {self.DEVICE}")
        self.send_error(c, "other-json", json={"device_id": other, "request_type": "REWARD"})
        self.send_error(c, "other-text", data=f"crash while sending for {other}")

        self.delete(c, key="del-1")
        bodies = self.error_bodies()
        self.assertEqual(len(bodies), 2)
        self.assertEqual(json.loads(bodies[0]), {"device_id": other, "request_type": "REWARD"})
        self.assertEqual(bodies[1], f"crash while sending for {other}")

    def test_short_device_id_only_matches_its_own_field(self):
        # A short ID could appear inside unrelated text, so only an exact device_id field counts.
        c = self.app()
        self.send_error(c, "mine", json={"device_id": "abc", "request_type": "REWARD"})
        self.send_error(c, "longer-id", json={"device_id": "abcdef12", "request_type": "REWARD"})
        self.send_error(c, "text", data="stack trace: abc at line 4")

        self.delete(c, device_id="abc", key="del-1")
        bodies = self.error_bodies()
        self.assertEqual(len(bodies), 2)
        self.assertEqual(json.loads(bodies[0])["device_id"], "abcdef12")
        self.assertEqual(bodies[1], "stack trace: abc at line 4")

    def test_delete_is_saved_after_restart(self):
        # The delete is committed: a fresh app on the same database file sees nothing left.
        c = self.app()
        self.populate(c, self.DEVICE)
        self.delete(c, key="del-1")
        fresh = create_app(database_path=self.path, api_key="", policy=EXAMPLE).test_client()
        for table in ("consent_records", "observations", "tasks", "bandits"):
            self.assertEqual(self.count(table, self.DEVICE), 0, table)
        r = self.decide(fresh, context_id="after-restart")
        self.assertIsNone(r.json["participant_version"])  # no participant bandit to load

    def test_device_with_no_data(self):
        r = self.delete(self.app(), device_id="never-seen-device")
        self.assertEqual((r.status_code, r.json), (200, {"success": True}))

    def test_validation(self):
        c = self.app()
        for body in ({}, {"device_id": ""}, {"device_id": 123}, {"device_id": None}):
            self.assertEqual(c.post("/participant/delete", json=body).status_code, 400, body)
        self.assertEqual(c.post("/participant/delete", data="nope").status_code, 400)

    def test_duplicate_idempotency_key(self):
        c = self.app()
        self.populate(c, self.DEVICE)
        first = self.delete(c, key="del-1")
        # New data arrives (e.g. a new consent), then the old delete is retried with its key.
        c.post("/consent", json={"device_id": self.DEVICE, "consented": True,
                                 "consent_time_utc": "2026-11-01T12:00:00Z"})
        second = self.delete(c, key="del-1")
        self.assertEqual((first.status_code, first.json), (second.status_code, second.json))
        self.assertEqual(self.count("consent_records", self.DEVICE), 1)  # not deleted again

    def test_consent_after_delete_starts_fresh(self):
        c = self.app()
        self.populate(c, self.DEVICE)
        self.delete(c)
        errors_before = self.count("error_reports")
        r = c.post("/consent", json={"device_id": self.DEVICE, "consented": True,
                                     "consent_time_utc": "2026-11-01T12:00:00Z"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.count("consent_records", self.DEVICE), 1)
        self.assertEqual(self.count("error_reports"), errors_before)  # not treated as a repeat

    def test_new_rewards_after_delete_start_from_prior(self):
        c = self.app()
        self.populate(c, self.DEVICE)
        self.delete(c)
        r = self.decide(c, context_id="after-delete")
        self.assertIsNone(r.json["participant_version"])

    def test_requires_api_key(self):
        app = create_app(database_path=self.path, api_key="secret", policy=EXAMPLE)
        c = app.test_client()
        self.assertEqual(self.delete(c).status_code, 401)


if __name__ == "__main__":
    unittest.main()
