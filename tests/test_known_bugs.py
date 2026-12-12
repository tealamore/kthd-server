"""Tests for known limitations that aren't fixed. Each is expected to fail; if one starts
passing, unittest reports an "unexpected success": remove its @expectedFailure then.

The reused Idempotency-Key case is accepted for now: the app makes every key a random UUID,
so a delete can't share a key with an earlier consent in practice."""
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


if __name__ == "__main__":
    unittest.main()
