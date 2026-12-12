"""POST /bandit/sync (CONTRACT.md, Sync Bandits)."""
import unittest

from app.bandit import encode, features, prior, reward_value

from tests.test_bandit import EXAMPLE, BanditApiTest, example_global, example_participant


class SyncTest(BanditApiTest):
    DEVICE = BanditApiTest.CONTEXT["device_id"]

    def observation(self, source="local", reward=True, **overrides):
        ctx = {k: v for k, v in self.CONTEXT.items() if k != "device_id"}
        rew = {k: v for k, v in self.REWARD.items() if k != "notification_shown"}
        return {
            **ctx,
            "decision": {"source": source, "notify": True, "probability": 0.5530,
                         "global_version": 42, "participant_version": 7, "policy_version": 1,
                         "notification_shown": True},
            "reward": rew if reward else None,
            **overrides,
        }

    def sync(self, client, observations=(), device_id=None, local_bandits=None):
        return client.post("/bandit/sync", json={
            "device_id": device_id or self.DEVICE,
            "observations": list(observations),
            "local_bandits": local_bandits,
        })

    def test_plain_download(self):
        c = self.app(global_=example_global())
        r = self.sync(c)
        self.assertEqual(r.status_code, 200, r.get_json())
        body = r.get_json()
        self.assertEqual(body["policy"], {
            "policy_version": 1, "alpha": 0.5, "min_probability": 0.1, "max_probability": 0.9,
            "noise_variance": 1.0, "features": {"app_types": ["SOCIAL", "GAME"]},
            "reward": EXAMPLE.reward_weights,
        })
        self.assertEqual(body["global"]["version"], 42)
        self.assertEqual(body["global"]["eta"], example_global().eta)
        self.assertIsNone(body["participant"])
        p = EXAMPLE.p
        self.assertEqual(len(body["global"]["precision"]), p)
        self.assertTrue(all(len(row) == p for row in body["global"]["precision"]))

    def test_local_observation_stored_and_applied(self):
        c = self.app(global_=example_global(), participant=example_participant())
        r = self.sync(c, [self.observation()])
        self.assertEqual(r.status_code, 200, r.get_json())
        body = r.get_json()
        # Worked example update applied to the global bandit.
        for got, want in zip(body["global"]["eta"], [1.15, 0.95, 0, 0.95, 1.35, 1.15, -0.2, 1.35]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(body["global"]["version"], 43)
        self.assertEqual(body["participant"]["version"], 8)
        [row] = self.rows()
        self.assertEqual(row["source"], "local")
        self.assertIsNone(row["backend_decision_delivered"])
        self.assertEqual(row["decision_endpoint"], "/bandit/sync")
        self.assertEqual(row["reward_endpoint"], "/bandit/sync")
        self.assertAlmostEqual(row["reward_value"], 0.95)
        self.assertEqual(row["notification_shown"], 1)
        self.assertEqual(row["global_version_after"], 43)

    def test_same_observation_twice_applies_once(self):
        c = self.app(global_=example_global())
        self.sync(c, [self.observation()])
        r = self.sync(c, [self.observation()])
        self.assertEqual(r.get_json()["global"]["version"], 43)
        self.assertEqual(len(self.rows()), 1)

    def test_reward_already_applied_by_reward_endpoint(self):
        c = self.app(global_=example_global())
        self.decide(c, draw=0.0)
        self.assertEqual(self.reward(c).status_code, 200)
        # /reward timed out on the phone, so the same reward comes again through sync.
        r = self.sync(c, [self.observation(source="backend")])
        self.assertEqual(r.get_json()["global"]["version"], 43)
        [row] = self.rows()
        self.assertEqual(row["reward_endpoint"], "/reward")

    def test_local_decision_replaces_undelivered_backend_decision(self):
        c = self.app(global_=example_global())
        self.decide(c, draw=0.99)  # backend said don't notify; the phone never saw it
        r = self.sync(c, [self.observation(source="local")])
        self.assertEqual(r.status_code, 200)
        [row] = self.rows()
        self.assertEqual(row["source"], "local")
        self.assertEqual(row["notify"], 1)
        self.assertEqual(row["backend_decision_delivered"], 0)
        self.assertAlmostEqual(row["probability"], 0.5530)
        # The reward was learned under the arm the phone actually played (notify).
        s = encode(EXAMPLE, "SOCIAL", True)
        g = example_global()
        x = features(s, 1)
        r_val = reward_value(EXAMPLE, True, True, 45)
        got = self.bandit()
        for j in range(EXAMPLE.p):
            self.assertAlmostEqual(got.eta[j], g.eta[j] + x[j] * r_val)

    def test_observation_without_reward_stored_not_applied(self):
        c = self.app()
        r = self.sync(c, [self.observation(reward=False)])
        self.assertEqual(r.get_json()["global"]["version"], 0)
        [row] = self.rows()
        self.assertIsNone(row["reward_applied_at"])
        # Its reward arrives in a later sync.
        r = self.sync(c, [self.observation()])
        self.assertEqual(r.get_json()["global"]["version"], 1)

    def test_creates_participant_bandit_from_prior(self):
        c = self.app()
        body = self.sync(c, [self.observation()]).get_json()
        self.assertEqual(body["participant"]["version"], 1)
        self.assertNotEqual(body["participant"]["eta"], prior(EXAMPLE).eta)

    def test_other_devices_context_skipped(self):
        c = self.app()
        self.sync(c, [self.observation()])
        r = self.sync(c, [self.observation()], device_id="someone-else")
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(r.get_json()["participant"])
        self.assertEqual(r.get_json()["global"]["version"], 1)

    def test_no_bandits_decision_with_nulls(self):
        c = self.app()
        obs = self.observation()
        obs["decision"].update(probability=0.5, global_version=None, participant_version=None,
                               policy_version=None, notification_shown=None)
        r = self.sync(c, [obs])
        self.assertEqual(r.status_code, 200, r.get_json())
        [row] = self.rows()
        self.assertIsNone(row["policy_version"])
        self.assertIsNone(row["notification_shown"])

    def test_local_bandits_accepted(self):
        c = self.app(global_=example_global())
        g = example_global()
        r = self.sync(c, [self.observation()], local_bandits={
            "policy_version": 1,
            "global": {"base_version": 42, "precision": g.precision, "eta": g.eta},
            "participant": None,
        })
        self.assertEqual(r.status_code, 200, r.get_json())

    def test_validation(self):
        c = self.app()
        self.assertEqual(c.post("/bandit/sync", json={"device_id": self.DEVICE}).status_code, 400)
        self.assertEqual(c.post("/bandit/sync", data="nope").status_code, 400)
        bad = self.observation()
        bad["decision"]["source"] = "phone"
        self.assertEqual(self.sync(c, [bad]).status_code, 400)
        bad = self.observation()
        del bad["reward"]
        self.assertEqual(self.sync(c, [bad]).status_code, 400)
        self.assertEqual(self.rows(), [])

    def test_deleted_participant_loses_bandit(self):
        c = self.app()
        self.sync(c, [self.observation()])
        c.post("/participant/delete", json={"device_id": self.DEVICE})
        body = self.sync(c).get_json()
        self.assertIsNone(body["participant"])
        self.assertEqual(body["global"]["version"], 1)  # global keeps what it learned


if __name__ == "__main__":
    unittest.main()
