"""Timestamps at the edges of what Python's datetime can hold."""
import os
import sqlite3
import tempfile
import unittest

from app import create_app

CONSENT = {"device_id": "8f3a21b4c5e67890", "consented": True}


class TimestampRangeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(database_path=os.path.join(self.tmp.name, "t.db"), api_key="")
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def consent(self, ts):
        return self.client.post("/consent", json={**CONSENT, "consent_time_utc": ts})

    def test_times_that_overflow_when_converted_to_utc_are_rejected(self):
        # Valid ISO 8601, but converting to UTC goes past year 1 or year 9999.
        for ts in ("0001-01-01T00:00:00+05:00", "9999-12-31T23:59:59-05:00"):
            r = self.consent(ts)
            self.assertEqual(r.status_code, 400, ts)
            self.assertEqual(r.json["error"], "Invalid request body")
        conn = sqlite3.connect(self.app.config["DATABASE_PATH"])
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM consent_records").fetchone()[0], 0)
        conn.close()

    def test_extreme_times_that_fit_in_utc_are_accepted(self):
        for ts in ("0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z", "0001-01-01T05:00:00+05:00"):
            self.assertEqual(self.consent(ts).status_code, 200, ts)


if __name__ == "__main__":
    unittest.main()
