"""Two copies of one request racing each other.

A retry can reach the server while the first copy is still running (the phone gave up
waiting, but the server didn't). The endpoints guard against this with unique keys; these
tests force the losing side of each race by having the "other copy" commit at the worst
moment, through a second database connection, and check that the loser answers exactly
like the winner and leaves no trace of its own.
"""
import json
import os
import random
import sqlite3
import tempfile
import unittest
from unittest import mock

from app import bandit, create_app


class RaceTest(unittest.TestCase):
    CONSENT = {"device_id": "8f3a21b4c5e67890", "consented": True,
               "consent_time_utc": "2026-10-21T12:00:00Z"}
    CONTEXT = {
        "context_id": "6b1f0c2e-8d4a-4b7e-9f3c-2a5d8e1b7c90",
        "task_id": 101,
        "device_id": "8f3a21b4c5e67890",
        "app_type": "SOCIAL",
        "continuous_duration": 300,
        "focused_task": True,
        "switch_count": 3,
        "timestamp": 1700000000000,
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.db")
        self.app = create_app(database_path=self.path, api_key="")
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def other_copy(self, sql, params):
        """Commit a write from another connection, as a concurrent request would."""
        conn = sqlite3.connect(self.path)
        conn.execute(sql, params)
        conn.commit()
        conn.close()

    def query(self, sql, params=()):
        conn = sqlite3.connect(self.path)
        rows = conn.execute(sql, params).fetchall()
        conn.close()
        return rows

    # --- Idempotency-Key ---------------------------------------------------------------

    def test_a_retry_that_finishes_first_wins_and_the_slower_copy_answers_like_it(self):
        winner = json.dumps({"success": True, "from": "the other copy"})
        real_now = __import__("app").now_utc
        calls = []

        def now_then_race():
            # The first call is the consent INSERT's timestamp, before this request has
            # written anything: the other copy commits the key right then.
            if not calls:
                self.other_copy(
                    "INSERT INTO idempotency_keys (key, endpoint, status, response, created_at)"
                    " VALUES (?, ?, ?, ?, ?)", ("k1", "/consent", 200, winner, real_now()))
            calls.append(1)
            return real_now()

        with mock.patch("app.now_utc", side_effect=now_then_race):
            r = self.client.post("/consent", json=self.CONSENT, headers={"Idempotency-Key": "k1"})

        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json, json.loads(winner))
        # The slower copy's own consent was rolled back with its key: nothing saved twice.
        self.assertEqual(self.query("SELECT COUNT(*) FROM consent_records"), [(0,)])
        self.assertEqual(self.query("SELECT response FROM idempotency_keys"), [(winner,)])

    def test_the_winners_status_code_is_replayed_too(self):
        real_now = __import__("app").now_utc
        calls = []

        def now_then_race():
            if not calls:
                self.other_copy(
                    "INSERT INTO idempotency_keys (key, endpoint, status, response, created_at)"
                    " VALUES (?, ?, ?, ?, ?)", ("k2", "/consent", 201, '{"success": true}', real_now()))
            calls.append(1)
            return real_now()

        with mock.patch("app.now_utc", side_effect=now_then_race):
            r = self.client.post("/consent", json=self.CONSENT, headers={"Idempotency-Key": "k2"})

        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.mimetype, "application/json")

    def test_after_a_lost_race_the_key_still_replays_the_winner(self):
        real_now = __import__("app").now_utc
        calls = []

        def now_then_race():
            if not calls:
                self.other_copy(
                    "INSERT INTO idempotency_keys (key, endpoint, status, response, created_at)"
                    " VALUES (?, ?, ?, ?, ?)", ("k3", "/consent", 200, '{"success": true}', real_now()))
            calls.append(1)
            return real_now()

        with mock.patch("app.now_utc", side_effect=now_then_race):
            self.client.post("/consent", json=self.CONSENT, headers={"Idempotency-Key": "k3"})

        # A third copy, after the race, gets the stored answer and still saves nothing.
        r = self.client.post("/consent", json=self.CONSENT, headers={"Idempotency-Key": "k3"})
        self.assertEqual(r.json, {"success": True})
        self.assertEqual(self.query("SELECT COUNT(*) FROM consent_records"), [(0,)])

    # --- /decision with the same context_id -------------------------------------------

    def other_decision(self, notify, probability):
        self.other_copy(
            """INSERT INTO observations
               (context_id, device_id, task_id, timestamp, app_type, continuous_duration,
                focused_task, switch_count, source, notify, probability, policy_version,
                global_version, participant_version, backend_decision_delivered,
                decision_received_at, decision_endpoint)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'backend', ?, ?, 1, 0, NULL, 1, ?, '/decision')""",
            (self.CONTEXT["context_id"], self.CONTEXT["device_id"], 101, 1700000000000,
             "SOCIAL", 300, 1, 3, int(notify), probability, "2026-12-12T00:00:00+00:00"))

    def test_two_decisions_for_one_context_give_the_phone_one_answer(self):
        real_probability = bandit.probability

        def probability_then_race(*args, **kwargs):
            # The other copy decides and commits while this one is still deciding.
            self.other_decision(notify=True, probability=0.9)
            return real_probability(*args, **kwargs)

        with mock.patch("app.bandit.probability", side_effect=probability_then_race), \
                mock.patch.object(random.SystemRandom, "random", return_value=0.99):
            r = self.client.post("/decision", json=self.CONTEXT)

        # This copy drew notify = false, but the phone must act on the decision that was
        # logged, so it gets the winner's notify = true and 0.9.
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json["notify"])
        self.assertEqual(r.json["probability"], 0.9)
        self.assertEqual(self.query("SELECT notify, probability FROM observations"), [(1, 0.9)])

    def test_a_decision_already_logged_is_returned_without_deciding_again(self):
        self.other_decision(notify=False, probability=0.2)

        with mock.patch("app.bandit.probability") as probability:
            r = self.client.post("/decision", json=self.CONTEXT)

        probability.assert_not_called()
        self.assertEqual((r.json["notify"], r.json["probability"]), (False, 0.2))
        self.assertEqual(self.query("SELECT COUNT(*) FROM observations"), [(1,)])


if __name__ == "__main__":
    unittest.main()
