"""Integers too big for SQLite's 64-bit columns must be refused with 400, not crash with 500."""
import os
import sqlite3
import tempfile
import unittest

from app import create_app

DEVICE = "8f3a21b4c5e67890"
TOO_BIG = 2 ** 63
DECISION = {"context_id": "c1", "task_id": 1, "device_id": DEVICE, "app_type": "GAME",
            "continuous_duration": 300, "focused_task": True, "switch_count": 0,
            "timestamp": 1_760_000_000_000}
REWARD = {"screen_locked": True, "app_closed": True, "time_to_close": 45,
          "window_started_at": 1_760_000_000_000, "window_recovered": False}


class IntegerRangeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "t.db")
        self.client = create_app(database_path=self.path, api_key="").test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def observations(self):
        conn = sqlite3.connect(self.path)
        try:
            return conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        finally:
            conn.close()

    def test_decision(self):
        for field in ("task_id", "continuous_duration", "switch_count", "timestamp"):
            for value in (TOO_BIG, 10 ** 30):
                r = self.client.post("/decision", json={**DECISION, field: value})
                self.assertEqual(r.status_code, 400, (field, value))
        r = self.client.post("/decision", json={**DECISION, "task_id": -TOO_BIG - 1})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.observations(), 0)

    def test_largest_values_still_accepted(self):
        biggest = {"task_id": TOO_BIG - 1, "continuous_duration": TOO_BIG - 1,
                   "switch_count": TOO_BIG - 1, "timestamp": TOO_BIG - 1}
        self.assertEqual(self.client.post("/decision", json={**DECISION, **biggest}).status_code, 200)
        r = self.client.post("/decision", json={**DECISION, "context_id": "c2", "task_id": -TOO_BIG})
        self.assertEqual(r.status_code, 200)

    def test_reward(self):
        self.client.post("/decision", json=DECISION)
        base = {**REWARD, "device_id": DEVICE, "context_id": "c1", "task_id": 1,
                "notification_shown": True}
        for field in ("time_to_close", "window_started_at", "task_id"):
            r = self.client.post("/reward", json={**base, field: TOO_BIG})
            self.assertEqual(r.status_code, 400, field)
        # A huge but storable time_to_close is clamped to 300 when computing R.
        self.assertEqual(self.client.post("/reward", json={**base, "time_to_close": TOO_BIG - 1}).status_code,
                         200)

    def test_sync(self):
        obs = {k: v for k, v in DECISION.items() if k != "device_id"}
        decision = {"source": "local", "notify": True, "probability": 0.5, "global_version": None,
                    "participant_version": None, "policy_version": None, "notification_shown": None}
        cases = [{"task_id": TOO_BIG}, {"timestamp": TOO_BIG},
                 {"decision": {**decision, "global_version": TOO_BIG}},
                 {"decision": {**decision, "policy_version": TOO_BIG}},
                 {"reward": {**REWARD, "time_to_close": TOO_BIG}}]
        for overrides in cases:
            body = {"device_id": DEVICE, "local_bandits": None,
                    "observations": [{**obs, "decision": decision, "reward": None, **overrides}]}
            self.assertEqual(self.client.post("/bandit/sync", json=body).status_code, 400, overrides)
        self.assertEqual(self.observations(), 0)


if __name__ == "__main__":
    unittest.main()
