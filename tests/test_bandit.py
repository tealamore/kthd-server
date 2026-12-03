"""Bandit math and POST /decision, checked against CONTRACT.md's worked example."""
import os
import random
import sqlite3
import tempfile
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


class DecisionTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
