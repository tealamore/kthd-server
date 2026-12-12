"""Bandit math and POST /decision, checked against CONTRACT.md's worked example."""
import json
import os
import random
import sqlite3
import tempfile
import threading
import unittest
from unittest import mock

from app import bandit_store, create_app
from app.bandit import Bandit, Policy, encode, features, probability, prior, reward_value, update

# The worked example's policy (CONTRACT.md, Bandit Model).
EXAMPLE = Policy(version=1, alpha=0.5, min_probability=0.1, max_probability=0.9, noise_variance=1.0,
                 app_types=("SOCIAL", "GAME"),
                 reward_weights={"screen_locked": 1 / 3, "app_closed": 1 / 3, "time_to_close": 1 / 3},
                 prior_precision=1.0)


def diag(value, p=8):
    return [[value if j == k else 0.0 for k in range(p)] for j in range(p)]


def example_global():
    return Bandit(version=42, precision=diag(2.0), eta=[0.2, 0, 0, 0, 0.4, 0.2, -0.2, 0.4])


def example_participant():
    return Bandit(version=7, precision=diag(4.0), eta=[0, 0, 0, 0, -1.6, 0, 0, 0.4])


class MathTest(unittest.TestCase):
    def test_encode(self):
        self.assertEqual(encode(EXAMPLE, "SOCIAL", True), [1, 0, 1])
        self.assertEqual(encode(EXAMPLE, "GAME", False), [0, 1, 0])
        self.assertEqual(encode(EXAMPLE, "UNDEFINED", True), [0, 0, 1])
        self.assertEqual(EXAMPLE.p, 8)

    def test_worked_example_probability(self):
        s = encode(EXAMPLE, "SOCIAL", True)
        self.assertAlmostEqual(probability(EXAMPLE, s, example_global(), example_participant()),
                               0.5530, places=4)

    def test_worked_example_global_only(self):
        s = encode(EXAMPLE, "SOCIAL", True)
        self.assertAlmostEqual(probability(EXAMPLE, s, example_global(), None), 0.6585, places=4)

    def test_worked_example_update(self):
        s = encode(EXAMPLE, "SOCIAL", True)
        r = reward_value(EXAMPLE, screen_locked=True, app_closed=True, time_to_close=45)
        self.assertAlmostEqual(r, 0.95)
        g = example_global()
        update(EXAMPLE, g, s, 1, r)
        expected_eta = [1.15, 0.95, 0, 0.95, 1.35, 1.15, -0.2, 1.35]
        for got, want in zip(g.eta, expected_eta):
            self.assertAlmostEqual(got, want)
        x = features(s, 1)
        self.assertEqual(x, [1, 1, 0, 1, 1, 1, 0, 1])
        for j in range(8):
            for k in range(8):
                self.assertEqual(g.precision[j][k], (2.0 if j == k else 0.0) + x[j] * x[k])
        self.assertEqual(g.version, 43)

    def test_update_divides_by_noise_variance(self):
        policy = Policy(**{**EXAMPLE.__dict__, "noise_variance": 0.25})
        b = prior(policy)
        update(policy, b, [1, 0, 0], 0, 0.5)
        self.assertEqual(b.precision[0][0], 1 + 4)
        self.assertEqual(b.eta[0], 0.5 * 4)

    def test_reward_value_range(self):
        self.assertEqual(reward_value(EXAMPLE, False, False, 300), 0)
        self.assertAlmostEqual(reward_value(EXAMPLE, True, True, 0), 1)
        self.assertEqual(reward_value(EXAMPLE, False, False, 900), 0)  # clamped to 300

    def test_prior_gives_one_half(self):
        s = encode(EXAMPLE, "GAME", False)
        self.assertEqual(probability(EXAMPLE, s, prior(EXAMPLE), prior(EXAMPLE)), 0.5)

    def test_probability_is_clamped(self):
        g = Bandit(version=1, precision=diag(1000.0), eta=[0, 0, 0, 0, 1000.0, 0, 0, 0])
        s = encode(EXAMPLE, "GAME", False)
        self.assertEqual(probability(EXAMPLE, s, g, None), 0.9)
        g.eta[4] = -1000.0
        self.assertEqual(probability(EXAMPLE, s, g, None), 0.1)

    def test_not_positive_definite_raises(self):
        g = Bandit(version=1, precision=diag(0.0), eta=[0.0] * 8)
        with self.assertRaises(ValueError):
            probability(EXAMPLE, [1, 0, 1], g, None)

    def test_invalid_policy_rejected(self):
        for change in ({"alpha": 1.5}, {"min_probability": 0.6}, {"max_probability": 0.4},
                       {"noise_variance": 0}, {"app_types": ("A", "A")},
                       {"reward_weights": {"screen_locked": 0.5, "app_closed": 0.5, "time_to_close": 0.5}}):
            with self.assertRaises(ValueError, msg=change):
                Policy(**{**EXAMPLE.__dict__, **change}).validate()

    def test_configured_policy_is_valid(self):
        bandit_store.configured_policy().validate()


class BanditApiTest(unittest.TestCase):
    """Shared setup for the endpoint tests. Has no tests of its own."""

    CONTEXT = {
        "context_id": "6b1f0c2e-8d4a-4b7e-9f3c-2a5d8e1b7c90",
        "task_id": 101,
        "device_id": "8f3a21b4c5e67890",
        "app_type": "SOCIAL",
        "continuous_duration": 64,
        "focused_task": True,
        "switch_count": 3,
        "timestamp": 1700000000000,
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.db")

    def tearDown(self):
        self.tmp.cleanup()

    def app(self, policy=EXAMPLE, global_=None, participant=None):
        app = create_app(database_path=self.path, api_key="", policy=policy)
        conn = sqlite3.connect(self.path)
        if global_:
            bandit_store.save_bandit(conn, policy, bandit_store.GLOBAL, global_)
        if participant:
            bandit_store.save_bandit(conn, policy, self.CONTEXT["device_id"], participant)
        conn.commit()
        conn.close()
        return app.test_client()

    def decide(self, client, draw=0.5, **overrides):
        with mock.patch.object(random.SystemRandom, "random", return_value=draw):
            return client.post("/decision", json={**self.CONTEXT, **overrides})

    def rows(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM observations")]
        conn.close()
        return rows

    REWARD = {"screen_locked": True, "app_closed": True, "time_to_close": 45,
              "notification_shown": True, "window_started_at": 1700000001200,
              "window_recovered": False}

    def reward(self, client, **overrides):
        body = {"device_id": self.CONTEXT["device_id"], "context_id": self.CONTEXT["context_id"],
                "task_id": self.CONTEXT["task_id"], **self.REWARD, **overrides}
        return client.post("/reward", json=body)

    def bandit(self, device_id=bandit_store.GLOBAL, policy=EXAMPLE):
        conn = sqlite3.connect(self.path)
        b = bandit_store.get_bandit(conn, policy, device_id)
        conn.close()
        return b


class DecisionTest(BanditApiTest):
    def test_worked_example(self):
        c = self.app(global_=example_global(), participant=example_participant())
        r = self.decide(c, draw=0.55)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(set(r.json), {"notify", "probability", "global_version",
                                       "participant_version", "policy_version"})
        self.assertAlmostEqual(r.json["probability"], 0.5530, places=4)
        self.assertTrue(r.json["notify"])  # 0.55 < 0.5530
        self.assertEqual((r.json["global_version"], r.json["participant_version"],
                          r.json["policy_version"]), (42, 7, 1))

    def test_notify_false_when_draw_above_probability(self):
        c = self.app(global_=example_global(), participant=example_participant())
        self.assertFalse(self.decide(c, draw=0.56).json["notify"])

    def test_no_participant_bandit(self):
        c = self.app(global_=example_global())
        r = self.decide(c)
        self.assertIsNone(r.json["participant_version"])
        self.assertAlmostEqual(r.json["probability"], 0.6585, places=4)

    def test_fresh_server_starts_at_one_half(self):
        r = self.decide(self.app(policy=bandit_store.configured_policy()))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["probability"], 0.5)
        self.assertEqual(r.json["global_version"], 0)

    def test_decision_stored(self):
        c = self.app(global_=example_global(), participant=example_participant())
        r = self.decide(c, draw=0.55)
        [row] = self.rows()
        for field, value in self.CONTEXT.items():
            self.assertEqual(row[field], int(value) if isinstance(value, bool) else value, field)
        self.assertEqual(row["source"], "backend")
        self.assertEqual(row["notify"], 1)
        self.assertEqual(row["probability"], r.json["probability"])
        self.assertEqual((row["global_version"], row["participant_version"], row["policy_version"]),
                         (42, 7, 1))
        self.assertEqual(row["backend_decision_delivered"], 1)
        self.assertEqual(row["decision_endpoint"], "/decision")
        self.assertTrue(row["decision_received_at"])
        self.assertIsNone(row["reward_applied_at"])

    def test_same_context_returns_stored_decision(self):
        c = self.app(global_=example_global())
        first = self.decide(c, draw=0.0)
        second = self.decide(c, draw=0.99)
        self.assertEqual(first.json, second.json)
        self.assertEqual(len(self.rows()), 1)

    def test_no_consent_needed(self):
        r = self.decide(self.app(), device_id="never-consented")
        self.assertEqual(r.status_code, 200)

    def test_unknown_app_type_accepted(self):
        self.assertEqual(self.decide(self.app(), app_type="SOMETHING_NEW").status_code, 200)

    def test_missing_fields(self):
        c = self.app()
        for field in self.CONTEXT:
            body = {k: v for k, v in self.CONTEXT.items() if k != field}
            r = c.post("/decision", json=body)
            self.assertEqual(r.status_code, 400, field)
        self.assertEqual(self.rows(), [])

    def test_wrong_types(self):
        c = self.app()
        for overrides in ({"context_id": ""}, {"task_id": "101"}, {"task_id": 1.5},
                          {"focused_task": "true"}, {"focused_task": 1}, {"timestamp": "now"},
                          {"continuous_duration": -1}, {"switch_count": None}):
            self.assertEqual(self.decide(c, **overrides).status_code, 400, overrides)
        self.assertEqual(self.rows(), [])

    def test_policy_change_without_version_bump_refuses_to_start(self):
        self.app()
        changed = Policy(**{**EXAMPLE.__dict__, "alpha": 0.7})
        with self.assertRaises(RuntimeError):
            create_app(database_path=self.path, api_key="", policy=changed)



class RewardTest(BanditApiTest):
    def test_worked_example_update(self):
        c = self.app(global_=example_global())
        self.assertTrue(self.decide(c, draw=0.0).json["notify"])  # A = 1
        r = self.reward(c)
        self.assertEqual((r.status_code, r.json), (200, {"success": True}))
        g = self.bandit()
        for got, want in zip(g.eta, [1.15, 0.95, 0, 0.95, 1.35, 1.15, -0.2, 1.35]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(g.version, 43)

    def test_creates_participant_bandit_from_prior(self):
        c = self.app(global_=example_global())
        self.decide(c, draw=0.99)  # A = 0
        self.reward(c)
        p = self.bandit(self.CONTEXT["device_id"])
        self.assertEqual(p.version, 1)
        x = features(encode(EXAMPLE, "SOCIAL", True), 0)
        for got, want in zip(p.eta, [0.95 * v for v in x]):
            self.assertAlmostEqual(got, want)
        # The next decision uses it.
        r = self.decide(c, context_id="next")
        self.assertEqual(r.json["participant_version"], 1)

    def test_reward_stored(self):
        c = self.app()
        self.decide(c, draw=0.0)
        self.reward(c)
        [row] = self.rows()
        for field in ("screen_locked", "app_closed", "time_to_close", "window_started_at",
                      "window_recovered", "notification_shown"):
            self.assertEqual(row[field], int(self.REWARD[field]), field)
        self.assertAlmostEqual(row["reward_value"], 0.95)
        self.assertEqual(row["reward_endpoint"], "/reward")
        self.assertTrue(row["reward_applied_at"])
        self.assertTrue(row["reward_received_at"])
        self.assertEqual((row["global_version_after"], row["participant_version_after"]), (1, 1))

    def test_same_context_twice_applies_once(self):
        c = self.app()
        self.decide(c)
        self.assertEqual(self.reward(c).status_code, 200)
        self.assertEqual(self.reward(c, time_to_close=0).status_code, 200)
        self.assertEqual(self.bandit().version, 1)
        self.assertEqual(self.rows()[0]["time_to_close"], 45)

    def test_unknown_context_404(self):
        c = self.app()
        self.assertEqual(self.reward(c).status_code, 404)
        self.assertEqual(self.bandit().version, 0)

    def test_other_devices_context_404(self):
        c = self.app()
        self.decide(c)
        self.assertEqual(self.reward(c, device_id="someone-else").status_code, 404)
        self.assertEqual(self.bandit().version, 0)

    def test_null_notification_shown_accepted(self):
        c = self.app()
        self.decide(c)
        self.assertEqual(self.reward(c, notification_shown=None).status_code, 200)
        self.assertIsNone(self.rows()[0]["notification_shown"])

    def test_late_out_of_range_time_to_close_is_clamped(self):
        c = self.app()
        self.decide(c, draw=0.0)
        self.assertEqual(self.reward(c, screen_locked=False, app_closed=False,
                                     time_to_close=400).status_code, 200)
        self.assertEqual(self.rows()[0]["reward_value"], 0)

    def test_reward_validation(self):
        c = self.app()
        self.decide(c)
        body = {"device_id": self.CONTEXT["device_id"], "context_id": self.CONTEXT["context_id"],
                "task_id": 101, **self.REWARD}
        for field in body:
            r = c.post("/reward", json={k: v for k, v in body.items() if k != field})
            self.assertEqual(r.status_code, 400, field)
        for overrides in ({"screen_locked": "true"}, {"time_to_close": 4.5},
                          {"window_recovered": None}, {"window_started_at": -1}):
            self.assertEqual(self.reward(c, **overrides).status_code, 400, overrides)
        self.assertEqual(self.bandit().version, 0)

    def test_concurrent_rewards_lose_no_updates(self):
        c = self.app()
        n = 40
        for i in range(n):
            self.decide(c, draw=0.0, context_id=f"ctx{i}", device_id=f"dev{i % 8}")
        app = create_app(database_path=self.path, api_key="", policy=EXAMPLE)
        errors = []

        def send(i):
            r = app.test_client().post("/reward", json={
                "device_id": f"dev{i % 8}", "context_id": f"ctx{i}", "task_id": 1, **self.REWARD})
            if r.status_code != 200:
                errors.append(r.status_code)

        threads = [threading.Thread(target=send, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        g = self.bandit()
        self.assertEqual(g.version, n)
        x = features(encode(EXAMPLE, "SOCIAL", True), 1)
        self.assertAlmostEqual(g.eta[0], n * 0.95 * x[0])          # every reward counted once
        self.assertAlmostEqual(g.precision[0][0], 1 + n * x[0] * x[0])
        self.assertEqual(sum(self.bandit(f"dev{d}").version for d in range(8)), n)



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
        """Give a device data in every table: consent, two observations, a bandit, error reports."""
        c.post("/consent", json={"device_id": device_id, "consented": True,
                                 "consent_time_utc": "2026-10-21T12:00:00Z"})
        c.post("/consent", json={"device_id": device_id, "consented": True,  # repeat -> server report
                                 "consent_time_utc": "2026-10-22T12:00:00Z"})
        for n in range(2):
            self.decide(c, draw=0.0, context_id=f"{device_id}-ctx{n}", device_id=device_id)
            self.reward(c, context_id=f"{device_id}-ctx{n}", device_id=device_id)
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
        for table in ("consent_records", "observations", "bandits"):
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
        for table in ("consent_records", "observations", "bandits"):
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
