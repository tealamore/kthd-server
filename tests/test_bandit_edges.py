"""Bandit math and storage pushed to their edges: extreme data, extreme settings, bad state."""
import json
import math
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from app import bandit, bandit_store, create_app
from app.bandit import Bandit, Policy, encode, features, prior, probability, reward_value, update
from app.db import connect, init_db, write_transaction

POLICY = bandit_store.configured_policy()


def policy(**overrides):
    fields = dict(version=1, alpha=0.5, min_probability=0.1, max_probability=0.9,
                  noise_variance=0.25, app_types=("SOCIAL", "GAME"),
                  reward_weights={"screen_locked": 1 / 3, "app_closed": 1 / 3, "time_to_close": 1 / 3},
                  prior_precision=1.0)
    fields.update(overrides)
    return Policy(**fields)


def symmetric(m):
    return all(math.isclose(m[i][j], m[j][i], rel_tol=0, abs_tol=1e-9)
               for i in range(len(m)) for j in range(len(m)))


class LearningTest(unittest.TestCase):
    """What many rewards of one kind do to the probability of notifying."""

    def train(self, p, arm, reward, n, s=None):
        s = s or encode(p, "SOCIAL", True)
        b = prior(p)
        for _ in range(n):
            update(p, b, s, arm, reward)
        return b, s

    def test_notifying_always_helps_pins_probability_at_the_ceiling(self):
        p = policy()
        g, s = self.train(p, 1, 1.0, 200)
        for _ in range(200):  # rewards for both arms, so the advantage is identified
            update(p, g, s, 0, 0.0)
        self.assertEqual(probability(p, s, g, None), p.max_probability)
        self.assertEqual(g.version, 400)

    def test_notifying_always_hurts_pins_probability_at_the_floor(self):
        p = policy()
        g, s = self.train(p, 1, 0.0, 200)
        for _ in range(200):
            update(p, g, s, 0, 1.0)
        self.assertEqual(probability(p, s, g, None), p.min_probability)

    def test_rewards_for_one_context_barely_move_an_unrelated_context(self):
        p = policy()
        g, s_social = self.train(p, 1, 1.0, 100, encode(p, "SOCIAL", False))
        for _ in range(100):
            update(p, g, s_social, 0, 0.0)
        s_game = encode(p, "GAME", False)
        # The shared intercept still moves GAME a little, but much less than SOCIAL.
        self.assertGreater(probability(p, s_social, g, None), probability(p, s_game, g, None))

    def test_huge_number_of_updates_stays_finite_and_symmetric(self):
        p = policy(noise_variance=1e-6)  # each update adds 1e6 to the precision
        g, s = self.train(p, 1, 1.0, 5000)
        for _ in range(5000):
            update(p, g, s, 0, 0.0)
        pi = probability(p, s, g, None)
        self.assertTrue(p.min_probability <= pi <= p.max_probability)
        self.assertTrue(all(math.isfinite(v) for row in g.precision for v in row))
        self.assertTrue(symmetric(g.precision))
        bandit._cholesky(g.precision)  # still positive-definite

    def test_huge_noise_variance_learns_almost_nothing(self):
        p = policy(noise_variance=1e9)
        g, s = self.train(p, 1, 1.0, 1000)
        self.assertAlmostEqual(probability(p, s, g, None), 0.5, places=3)

    def test_rewards_only_ever_for_one_arm_keep_probability_valid(self):
        p = policy()
        for arm in (0, 1):
            g, s = self.train(p, arm, 1.0, 500)
            pi = probability(p, s, g, None)
            self.assertTrue(p.min_probability <= pi <= p.max_probability, (arm, pi))

    def test_update_order_does_not_matter(self):
        p = policy()
        s1, s2 = encode(p, "SOCIAL", True), encode(p, "GAME", False)
        a, b = prior(p), prior(p)
        for s, arm, r in [(s1, 1, 0.9), (s2, 0, 0.1), (s1, 0, 0.4)]:
            update(p, a, s, arm, r)
        for s, arm, r in [(s1, 0, 0.4), (s1, 1, 0.9), (s2, 0, 0.1)]:
            update(p, b, s, arm, r)
        for ra, rb in zip(a.precision, b.precision):
            for x, y in zip(ra, rb):
                self.assertAlmostEqual(x, y)
        for x, y in zip(a.eta, b.eta):
            self.assertAlmostEqual(x, y)


class AlphaAndClampTest(unittest.TestCase):
    def setUp(self):
        self.s = encode(policy(), "SOCIAL", True)
        self.good, self.bad = prior(policy()), prior(policy())
        for _ in range(100):
            update(policy(), self.good, self.s, 1, 1.0)
            update(policy(), self.good, self.s, 0, 0.0)
            update(policy(), self.bad, self.s, 1, 0.0)
            update(policy(), self.bad, self.s, 0, 1.0)

    def test_alpha_one_ignores_the_participant(self):
        p = policy(alpha=1.0, min_probability=0.0, max_probability=1.0)
        self.assertEqual(probability(p, self.s, self.good, self.bad),
                         probability(p, self.s, self.good, None))

    def test_alpha_zero_ignores_the_global_bandit(self):
        p = policy(alpha=0.0, min_probability=0.0, max_probability=1.0)
        self.assertEqual(probability(p, self.s, self.bad, self.good),
                         probability(p, self.s, self.good, None))

    def test_opposite_bandits_roughly_cancel_at_alpha_one_half(self):
        p = policy(alpha=0.5, min_probability=0.0, max_probability=1.0)
        blended = probability(p, self.s, self.good, self.bad)
        self.assertAlmostEqual(blended, 0.5, places=1)
        self.assertLess(probability(p, self.s, self.bad, None), blended)
        self.assertLess(blended, probability(p, self.s, self.good, None))

    def test_no_clamp_reaches_zero_and_one(self):
        p = policy(min_probability=0.0, max_probability=1.0)
        self.assertGreater(probability(p, self.s, self.good, None), 0.999)
        self.assertLess(probability(p, self.s, self.bad, None), 0.001)

    def test_clamp_to_a_single_value(self):
        p = policy(min_probability=0.5, max_probability=0.5)
        for b in (self.good, self.bad, prior(p)):
            self.assertEqual(probability(p, self.s, b, None), 0.5)

    def test_zero_variance_falls_back_to_the_sign_of_the_mean(self):
        # Can't happen with a positive-definite precision, but the code handles it.
        p = policy(min_probability=0.0, max_probability=1.0)
        for mean, want in ((0.3, 1.0), (-0.3, 0.0), (0.0, 0.5)):
            with mock.patch.object(bandit, "_mean_and_variance", return_value=(mean, 0.0)):
                self.assertEqual(probability(p, self.s, self.good, None), want, mean)


class RewardValueTest(unittest.TestCase):
    def test_time_to_close_edges(self):
        p = policy(reward_weights={"screen_locked": 0, "app_closed": 0, "time_to_close": 1})
        for ttc, want in ((0, 1.0), (1, 1 - 1 / 300), (150, 0.5), (299, 1 / 300), (300, 0.0),
                          (301, 0.0), (10 ** 9, 0.0), (-1, 1.0), (-(10 ** 9), 1.0)):
            self.assertAlmostEqual(reward_value(p, False, False, ttc), want, msg=ttc)

    def test_never_closed_scores_zero_on_time(self):
        # The phone sends 300 when the app was never closed (CONTRACT.md).
        self.assertAlmostEqual(reward_value(POLICY, False, False, 300), 0.0)

    def test_every_combination_is_in_zero_to_one(self):
        for weights in ({"screen_locked": 1, "app_closed": 0, "time_to_close": 0},
                        {"screen_locked": 0.2, "app_closed": 0.3, "time_to_close": 0.5},
                        POLICY.reward_weights):
            p = policy(reward_weights=weights)
            for locked in (False, True):
                for closed in (False, True):
                    for ttc in (-5, 0, 45, 300, 999):
                        r = reward_value(p, locked, closed, ttc)
                        self.assertTrue(-1e-12 <= r <= 1 + 1e-12, (weights, locked, closed, ttc, r))

    def test_best_and_worst_rewards(self):
        self.assertAlmostEqual(reward_value(POLICY, True, True, 0), 1.0)
        self.assertAlmostEqual(reward_value(POLICY, False, False, 300), 0.0)


class EncodingTest(unittest.TestCase):
    def test_app_type_match_is_exact(self):
        p = policy()
        for app_type in ("social", "Social", " SOCIAL", "SOCIAL ", "SOCIAL\u0000", ""):
            self.assertEqual(encode(p, app_type, False), [0.0, 0.0, 0.0], repr(app_type))

    def test_every_configured_app_type_has_its_own_column(self):
        rows = [encode(POLICY, t, False) for t in POLICY.app_types]
        for i, row in enumerate(rows):
            self.assertEqual(row.index(1.0), i)
            self.assertEqual(sum(row), 1.0)
        self.assertEqual(len(rows[0]), POLICY.d)

    def test_features_and_advantage_lengths(self):
        s = encode(POLICY, "GAME", True)
        self.assertEqual(len(features(s, 0)), POLICY.p)
        self.assertEqual(len(features(s, 1)), POLICY.p)
        self.assertEqual(features(s, 0)[POLICY.d + 1:], [0.0] * (POLICY.d + 1))
        self.assertEqual(bandit.advantage(s), [a - b for a, b in zip(features(s, 1), features(s, 0))])


class PolicyValidationTest(unittest.TestCase):
    def test_each_bad_setting_is_named(self):
        cases = {
            "alpha": dict(alpha=1.01), "min_probability": dict(min_probability=-0.1),
            "max_probability": dict(max_probability=0.49), "noise_variance": dict(noise_variance=0.0),
            "prior_precision": dict(prior_precision=-1.0),
            "non-negative": dict(reward_weights={"screen_locked": -0.5, "app_closed": 1.0,
                                                 "time_to_close": 0.5}),
            "sum to 1": dict(reward_weights={"screen_locked": 0.5, "app_closed": 0.5,
                                             "time_to_close": 0.5}),
            "screen_locked, app_closed": dict(reward_weights={"screen_locked": 0.5, "app_closed": 0.5}),
            "unique": dict(app_types=("GAME", "GAME")),
        }
        for expected, overrides in cases.items():
            with self.assertRaises(ValueError, msg=expected) as ctx:
                policy(**overrides).validate()
            self.assertIn(expected, str(ctx.exception))

    def test_nan_settings_are_rejected(self):
        for overrides in (dict(alpha=math.nan), dict(noise_variance=math.nan),
                          dict(min_probability=math.nan), dict(prior_precision=math.nan)):
            with self.assertRaises(ValueError, msg=overrides):
                policy(**overrides).validate()

    def test_several_problems_reported_together(self):
        with self.assertRaises(ValueError) as ctx:
            policy(alpha=2, noise_variance=-1).validate()
        self.assertIn("alpha", str(ctx.exception))
        self.assertIn("noise_variance", str(ctx.exception))

    def test_phone_never_gets_the_prior(self):
        self.assertNotIn("prior_precision", POLICY.wire())
        self.assertIn("prior_precision", POLICY.config())

    def test_not_positive_definite_matrices(self):
        for m in ([[0.0]], [[-1.0]], [[1.0, 2.0], [2.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]):
            with self.assertRaises(ValueError, msg=m):
                bandit._cholesky(m)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "t.db")
        init_db(self.path)
        self.conn = connect(self.path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_setup_twice_keeps_the_global_bandit(self):
        bandit_store.setup(self.conn, POLICY)
        g = bandit_store.get_bandit(self.conn, POLICY, bandit_store.GLOBAL)
        update(POLICY, g, encode(POLICY, "GAME", True), 1, 1.0)
        bandit_store.save_bandit(self.conn, POLICY, bandit_store.GLOBAL, g)
        self.conn.commit()
        bandit_store.setup(self.conn, POLICY)  # a restart must not reset what was learned
        self.assertEqual(bandit_store.get_bandit(self.conn, POLICY, bandit_store.GLOBAL).version, 1)

    def test_invalid_policy_refuses_to_start_and_stores_nothing(self):
        with self.assertRaises(ValueError):
            bandit_store.setup(self.conn, policy(alpha=5))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0], 0)

    def test_bandits_from_another_policy_version_refuse_to_start(self):
        bandit_store.setup(self.conn, policy(version=1))
        with self.assertRaises(RuntimeError) as ctx:
            bandit_store.setup(self.conn, policy(version=2))
        self.assertIn("isn't implemented", str(ctx.exception))

    def test_new_version_with_same_settings_still_refuses_while_old_bandits_exist(self):
        bandit_store.setup(self.conn, policy(version=1))
        with self.assertRaises(RuntimeError):
            bandit_store.setup(self.conn, policy(version=2))

    def test_unknown_device_has_no_bandit(self):
        bandit_store.setup(self.conn, POLICY)
        self.assertIsNone(bandit_store.get_bandit(self.conn, POLICY, "never-seen"))

    def test_saved_bandit_round_trips_exactly(self):
        bandit_store.setup(self.conn, POLICY)
        b = prior(POLICY)
        b.eta[0] = 0.1 + 0.2  # a float that doesn't print short
        b.precision[1][1] = 1e-300
        b.version = 2 ** 53
        bandit_store.save_bandit(self.conn, POLICY, "dev", b)
        got = bandit_store.get_bandit(self.conn, POLICY, "dev")
        self.assertEqual((got.version, got.precision, got.eta), (b.version, b.precision, b.eta))

    def test_app_refuses_to_start_on_a_database_with_other_bandits(self):
        bandit_store.setup(self.conn, policy(version=7))
        self.conn.close()
        with self.assertRaises(RuntimeError):
            create_app(database_path=self.path, api_key="")
        self.conn = connect(self.path)


class WriteTransactionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "t.db")
        init_db(self.path)
        self.conn = connect(self.path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def count(self):
        other = sqlite3.connect(self.path)
        try:
            return other.execute("SELECT COUNT(*) FROM error_reports").fetchone()[0]
        finally:
            other.close()

    def insert(self, body):
        self.conn.execute("INSERT INTO error_reports (body, received_at) VALUES (?, 'now')", (body,))

    def test_exception_rolls_back_everything_in_the_block(self):
        with self.assertRaises(KeyError):
            with write_transaction(self.conn):
                self.insert("a")
                self.insert("b")
                raise KeyError("boom")
        self.assertEqual(self.count(), 0)
        self.assertFalse(self.conn.in_transaction)

    def test_keyboard_interrupt_rolls_back_too(self):
        with self.assertRaises(KeyboardInterrupt):
            with write_transaction(self.conn):
                self.insert("a")
                raise KeyboardInterrupt
        self.assertEqual(self.count(), 0)

    def test_open_transaction_is_committed_before_starting(self):
        self.insert("earlier")  # left uncommitted by the caller
        self.assertTrue(self.conn.in_transaction)
        with self.assertRaises(ValueError):
            with write_transaction(self.conn):
                self.insert("inside")
                raise ValueError
        self.assertEqual(self.count(), 1)  # the earlier write survived the rollback

    def test_success_commits(self):
        with write_transaction(self.conn):
            self.insert("a")
        self.assertEqual(self.count(), 1)

    def test_holds_the_write_lock_from_the_start(self):
        other = connect(self.path)
        other.execute("PRAGMA busy_timeout = 0")
        try:
            with write_transaction(self.conn):
                with self.assertRaises(sqlite3.OperationalError):
                    other.execute("BEGIN IMMEDIATE")
        finally:
            other.close()


if __name__ == "__main__":
    unittest.main()
