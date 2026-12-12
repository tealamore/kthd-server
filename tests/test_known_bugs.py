"""Tests for known bugs that aren't fixed yet. Each is expected to fail until its fix lands;
when one starts passing, unittest reports an "unexpected success": remove its
@expectedFailure then."""
import json
import os
import sqlite3
import tempfile
import unittest

from app import create_app

DEVICE = "8f3a21b4c5e67890"


class KnownBugsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "t.db")
        self.client = create_app(database_path=self.path, api_key="").test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def count(self, sql):
        conn = sqlite3.connect(self.path)
        try:
            return conn.execute(sql).fetchone()[0]
        finally:
            conn.close()

    @unittest.expectedFailure
    def test_idempotency_key_reused_on_another_endpoint_still_deletes(self):
        # Keys are looked up without the endpoint, so a /participant/delete that happens to
        # reuse a /consent key gets the stored consent answer and deletes nothing.
        self.client.post("/consent", json={"device_id": DEVICE, "consented": True,
                                           "consent_time_utc": "2026-10-21T12:00:00Z"},
                         headers={"Idempotency-Key": "k"})
        r = self.client.post("/participant/delete", json={"device_id": DEVICE},
                             headers={"Idempotency-Key": "k"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.count("SELECT COUNT(*) FROM consent_records"), 0)

    @unittest.expectedFailure
    def test_largest_sync_the_schema_allows_fits_the_size_limit(self):
        # /bandit/sync accepts up to 5000 observations, but 5000 realistic ones are about
        # 2.3 MB and the body limit is 1 MiB, so they get 413 every time. The phone sends all
        # pending observations at once, so after roughly 2,200 it can never sync again.
        obs = {"context_id": "00000000-0000-0000-0000-000000000000", "task_id": 1,
               "app_type": "PRODUCTIVITY", "continuous_duration": 300, "focused_task": True,
               "switch_count": 3, "timestamp": 1_760_000_000_000,
               "decision": {"source": "local", "notify": True, "probability": 0.5,
                            "global_version": 12, "participant_version": 3,
                            "policy_version": 1, "notification_shown": True},
               "reward": {"screen_locked": True, "app_closed": True, "time_to_close": 45,
                          "window_started_at": 1_760_000_000_000, "window_recovered": False}}
        observations = [{**obs, "context_id": f"{i:08d}-0000-4000-8000-000000000000"}
                        for i in range(5000)]
        body = json.dumps({"device_id": DEVICE, "observations": observations,
                           "local_bandits": None}, separators=(",", ":"))
        r = self.client.post("/bandit/sync", data=body, content_type="application/json")
        self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
