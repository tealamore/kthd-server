"""The 2,000-observation cap on /bandit/sync, and why it's 2,000: a full sync has to fit the
1 MiB request limit, or the phone gets 413 on every try (see CONTRACT.md, *Sync Bandits*)."""
import json
import os
import tempfile
import unittest

from app import create_app

DEVICE = "8f3a21b4c5e67890"
ONE_MIB = 1024 * 1024


def observation(i, **largest):
    """A realistic observation; with largest=True every field holds the biggest value it can
    realistically take during the study."""
    big = bool(largest.get("largest"))
    return {"context_id": f"{i:08d}-0000-4000-8000-000000000000",
            "task_id": 123456 if big else 1,
            "app_type": "ACCESSIBILITY" if big else "PRODUCTIVITY",
            "continuous_duration": 86400 if big else 300, "focused_task": True,
            "switch_count": 999 if big else 3, "timestamp": 1_760_000_000_000 + i,
            "decision": {"source": "local", "notify": True,
                         "probability": 0.55303491234567891 if big else 0.5,
                         "global_version": 123456 if big else 12,
                         "participant_version": 12345 if big else 3,
                         "policy_version": 1, "notification_shown": True},
            "reward": {"screen_locked": True, "app_closed": True,
                       "time_to_close": 300 if big else 45,
                       "window_started_at": 1_760_000_000_000 + i, "window_recovered": False}}


class SyncLimitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.client = create_app(database_path=os.path.join(self.tmp.name, "t.db"),
                                 api_key="").test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def body(self, n, **largest):
        return json.dumps({"device_id": DEVICE,
                           "observations": [observation(i, **largest) for i in range(n)],
                           "local_bandits": None}, separators=(",", ":"))

    def sync(self, body):
        return self.client.post("/bandit/sync", data=body, content_type="application/json")

    def test_a_full_sync_of_typical_observations_is_accepted(self):
        body = self.body(2000)
        self.assertLess(len(body), 950_000)
        r = self.sync(body)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])

    def test_a_full_sync_of_the_largest_observations_still_fits(self):
        # The phone's local bandits (p = 22) add about 20 KB on top, so leave that much room.
        body = self.body(2000, largest=True)
        self.assertLess(len(body) + 20 * 1024, ONE_MIB)
        self.assertEqual(self.sync(body).status_code, 200)

    def test_one_observation_more_is_refused_as_a_bad_request(self):
        r = self.sync(self.body(2001))
        self.assertEqual(r.status_code, 400)

    def test_a_refused_sync_learns_nothing(self):
        self.sync(self.body(2001))
        r = self.sync(json.dumps({"device_id": DEVICE, "observations": [], "local_bandits": None}))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["global"]["version"], 0)


if __name__ == "__main__":
    unittest.main()
