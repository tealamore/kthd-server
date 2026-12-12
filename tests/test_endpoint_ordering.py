"""/decision, /reward, /bandit/sync and /participant/delete arriving in awkward orders,
twice, from the wrong device, or at the same time."""
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from unittest import mock

from app import bandit_store, create_app
from app.bandit import encode, prior, reward_value, update

DEVICE = "8f3a21b4c5e67890"
OTHER = "0123456789abcdef"


class OrderingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "t.db")
        self.flask_app = create_app(database_path=self.path, api_key="")
        self.policy = self.flask_app.config["POLICY"]
        self.client = self.flask_app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    # ---------- helpers ----------

    def decide(self, context_id="c1", device_id=DEVICE, notify=True, **overrides):
        body = {"context_id": context_id, "task_id": 1, "device_id": device_id, "app_type": "GAME",
                "continuous_duration": 300, "focused_task": True, "switch_count": 2,
                "timestamp": 1_760_000_000_000, **overrides}
        # random() below the probability means notify.
        with mock.patch("random.SystemRandom.random", return_value=0.0 if notify else 0.99):
            return self.client.post("/decision", json=body)

    def reward(self, context_id="c1", device_id=DEVICE, locked=True, closed=True, ttc=45):
        return self.client.post("/reward", json={
            "device_id": device_id, "context_id": context_id, "task_id": 1,
            "screen_locked": locked, "app_closed": closed, "time_to_close": ttc,
            "window_started_at": 1_760_000_000_000, "window_recovered": False,
            "notification_shown": True})

    def observation(self, context_id="c1", source="local", notify=True, reward=True, ttc=45):
        return {
            "context_id": context_id, "task_id": 1, "app_type": "GAME", "continuous_duration": 300,
            "focused_task": True, "switch_count": 2, "timestamp": 1_760_000_000_000,
            "decision": {"source": source, "notify": notify, "probability": 0.5,
                         "global_version": None, "participant_version": None,
                         "policy_version": None, "notification_shown": notify},
            "reward": {"screen_locked": True, "app_closed": True, "time_to_close": ttc,
                       "window_started_at": 1_760_000_000_000, "window_recovered": False}
            if reward else None,
        }

    def sync(self, observations=(), device_id=DEVICE, client=None):
        return (client or self.client).post("/bandit/sync", json={
            "device_id": device_id, "observations": list(observations), "local_bandits": None})

    def row(self, context_id="c1"):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute("SELECT * FROM observations WHERE context_id = ?",
                                (context_id,)).fetchone()
        finally:
            conn.close()

    def count(self, table):
        conn = sqlite3.connect(self.path)
        try:
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        finally:
            conn.close()

    def bandit(self, device_id=bandit_store.GLOBAL):
        conn = sqlite3.connect(self.path)
        try:
            return bandit_store.get_bandit(conn, self.policy, device_id)
        finally:
            conn.close()

    def expected_after(self, steps):
        """A prior updated with (arm, ttc) rewards for the GAME/focused context."""
        b = prior(self.policy)
        s = encode(self.policy, "GAME", True)
        for arm, ttc in steps:
            update(self.policy, b, s, arm, reward_value(self.policy, True, True, ttc))
        return b

    def assertBanditEqual(self, got, want):
        self.assertEqual(got.version, want.version)
        for a, b in zip(got.eta, want.eta):
            self.assertAlmostEqual(a, b)
        for ra, rb in zip(got.precision, want.precision):
            for a, b in zip(ra, rb):
                self.assertAlmostEqual(a, b)

    # ---------- /reward ----------

    def test_reward_before_its_decision_is_refused_and_works_after(self):
        self.assertEqual(self.reward().status_code, 404)
        self.assertIsNone(self.row())
        self.assertEqual(self.bandit().version, 0)
        self.decide()
        self.assertEqual(self.reward().status_code, 200)
        self.assertEqual(self.bandit().version, 1)

    def test_second_reward_with_other_values_is_ignored(self):
        self.decide()
        self.reward(ttc=45)
        self.assertEqual(self.reward(locked=False, closed=False, ttc=300).status_code, 200)
        row = self.row()
        self.assertEqual((row["screen_locked"], row["app_closed"], row["time_to_close"]), (1, 1, 45))
        self.assertBanditEqual(self.bandit(), self.expected_after([(1, 45)]))

    def test_reward_from_another_device_changes_nothing(self):
        self.decide()
        self.assertEqual(self.reward(device_id=OTHER).status_code, 404)
        self.assertIsNone(self.row()["reward_applied_at"])
        self.assertEqual(self.bandit().version, 0)
        self.assertIsNone(self.bandit(OTHER))

    def test_reward_uses_the_arm_actually_played(self):
        self.decide(notify=False)
        self.reward(ttc=45)
        self.assertBanditEqual(self.bandit(), self.expected_after([(0, 45)]))

    # ---------- /decision ----------

    def test_another_device_reusing_a_context_id_gets_the_first_decision(self):
        # context_ids are UUIDs, so this only happens by mistake; nothing is stored for OTHER.
        first = self.decide(notify=True).get_json()
        second = self.decide(device_id=OTHER, notify=False).get_json()
        self.assertEqual(first, second)
        self.assertEqual(self.row()["device_id"], DEVICE)
        self.assertEqual(self.count("observations"), 1)

    def test_decision_is_recorded_even_if_the_answer_is_lost(self):
        # The phone may never see this answer; the row is what /bandit/sync later corrects.
        self.decide()
        row = self.row()
        self.assertEqual((row["source"], row["backend_decision_delivered"]), ("backend", 1))

    # ---------- /bandit/sync ----------

    def test_sync_then_late_reward_applies_once_with_the_sync_values(self):
        self.decide()
        self.sync([self.observation(source="backend", ttc=10)])
        self.assertEqual(self.reward(ttc=200).status_code, 200)
        self.assertEqual(self.row()["time_to_close"], 10)
        self.assertEqual(self.row()["reward_endpoint"], "/bandit/sync")
        self.assertBanditEqual(self.bandit(), self.expected_after([(1, 10)]))

    def test_local_decision_after_a_lost_backend_one_trains_the_local_arm(self):
        self.decide(notify=True)          # the phone timed out and never saw this
        self.sync([self.observation(source="local", notify=False)])
        row = self.row()
        self.assertEqual((row["source"], row["notify"], row["backend_decision_delivered"]),
                         ("local", 0, 0))
        self.assertBanditEqual(self.bandit(), self.expected_after([(0, 45)]))

    def test_rewarded_backend_decision_is_not_replaced_by_a_later_local_claim(self):
        self.decide(notify=True)
        self.reward(ttc=45)
        self.sync([self.observation(source="local", notify=False, ttc=300)])
        row = self.row()
        self.assertEqual((row["source"], row["notify"], row["time_to_close"]), ("backend", 1, 45))
        self.assertEqual(self.bandit().version, 1)

    def test_observation_first_without_reward_then_with_it(self):
        self.sync([self.observation(reward=False)])
        self.assertEqual(self.bandit().version, 0)
        self.sync([self.observation(reward=True)])
        self.assertEqual(self.bandit().version, 1)
        self.sync([self.observation(reward=True)])
        self.assertEqual(self.bandit().version, 1)

    def test_same_context_twice_in_one_sync_applies_once(self):
        r = self.sync([self.observation(ttc=10), self.observation(ttc=290)])
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["global"]["version"], 1)
        self.assertEqual(self.row()["time_to_close"], 10)

    def test_other_devices_contexts_in_a_sync_are_skipped_but_own_ones_applied(self):
        self.decide(context_id="theirs", device_id=OTHER)
        r = self.sync([self.observation("theirs", source="local", notify=False),
                       self.observation("mine")])
        self.assertEqual(r.status_code, 200)
        theirs = self.row("theirs")
        self.assertEqual((theirs["device_id"], theirs["source"]), (OTHER, "backend"))
        self.assertIsNone(theirs["reward_applied_at"])
        self.assertIsNotNone(self.row("mine")["reward_applied_at"])
        self.assertEqual(self.bandit().version, 1)
        self.assertIsNone(self.bandit(OTHER))

    def test_failed_sync_rolls_back_every_observation(self):
        with mock.patch.object(bandit_store, "apply_reward", side_effect=[None, RuntimeError("disk")]):
            self.flask_app.testing = False  # let the error become a 500
            r = self.sync([self.observation("a"), self.observation("b")])
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.count("observations"), 0)
        self.assertEqual(self.bandit().version, 0)

    def test_sync_for_an_unknown_device_returns_no_participant(self):
        body = self.sync(device_id="brand-new").get_json()
        self.assertIsNone(body["participant"])
        self.assertEqual(body["global"]["version"], 0)

    # ---------- /participant/delete ----------

    def test_after_delete_old_rewards_are_refused_and_new_data_starts_fresh(self):
        self.decide()
        self.reward()
        self.assertEqual(self.client.post("/participant/delete", json={"device_id": DEVICE}).status_code,
                         200)
        self.assertEqual(self.reward().status_code, 404)
        self.assertIsNone(self.bandit(DEVICE))
        self.assertEqual(self.bandit().version, 1)  # the global bandit keeps what it learned
        r = self.decide(context_id="c2").get_json()
        self.assertIsNone(r["participant_version"])

    def test_delete_leaves_other_devices_alone(self):
        self.decide(context_id="mine")
        self.decide(context_id="theirs", device_id=OTHER)
        self.reward("theirs", device_id=OTHER)
        self.client.post("/participant/delete", json={"device_id": DEVICE})
        self.assertIsNone(self.row("mine"))
        self.assertIsNotNone(self.row("theirs")["reward_applied_at"])
        self.assertIsNotNone(self.bandit(OTHER))

    def test_global_bandit_cannot_be_deleted_by_an_empty_device_id(self):
        r = self.client.post("/participant/delete", json={"device_id": ""})
        self.assertEqual(r.status_code, 400)
        self.assertIsNotNone(self.bandit())

    # ---------- at the same time ----------

    def run_threads(self, jobs):
        errors = []
        barrier = threading.Barrier(len(jobs))

        def wrap(job):
            client = self.flask_app.test_client()
            barrier.wait()
            try:
                job(client)
            except Exception as e:  # noqa: BLE001 - reported below
                errors.append(e)

        threads = [threading.Thread(target=wrap, args=(job,)) for job in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_rewards_and_syncs_at_once_lose_no_global_updates(self):
        for i in range(8):
            self.decide(context_id=f"r{i}")
        statuses = []

        def via_reward(i):
            return lambda c: statuses.append(c.post("/reward", json={
                "device_id": DEVICE, "context_id": f"r{i}", "task_id": 1, "screen_locked": True,
                "app_closed": True, "time_to_close": 45, "window_started_at": 0,
                "window_recovered": False, "notification_shown": True}).status_code)

        def via_sync(i):
            return lambda c: statuses.append(self.sync([self.observation(f"s{i}")], client=c).status_code)

        self.run_threads([via_reward(i) for i in range(8)] + [via_sync(i) for i in range(8)])
        self.assertEqual(statuses, [200] * 16)
        self.assertEqual(self.bandit().version, 16)
        self.assertEqual(self.bandit(DEVICE).version, 16)

    def test_same_reward_through_both_endpoints_at_once_applies_once(self):
        for i in range(5):
            self.decide(context_id=f"c{i}")
        jobs = []
        for i in range(5):
            jobs.append(lambda c, i=i: c.post("/reward", json={
                "device_id": DEVICE, "context_id": f"c{i}", "task_id": 1, "screen_locked": True,
                "app_closed": True, "time_to_close": 45, "window_started_at": 0,
                "window_recovered": False, "notification_shown": True}))
            jobs.append(lambda c, i=i: self.sync([self.observation(f"c{i}", source="backend")],
                                                 client=c))
        self.run_threads(jobs)
        self.assertEqual(self.bandit().version, 5)


if __name__ == "__main__":
    unittest.main()
