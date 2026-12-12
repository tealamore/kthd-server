"""Request bodies over MAX_CONTENT_LENGTH are rejected."""
import unittest

from tests.test_bandit import BanditApiTest


class SizeLimitTest(BanditApiTest):
    def test_oversized_body_rejected(self):
        c = self.app()
        r = c.post("/error", data="x" * (1024 * 1024 + 1), content_type="application/json")
        self.assertEqual(r.status_code, 413)

    def test_normal_error_report_accepted(self):
        c = self.app()
        r = c.post("/error", json={"device_id": "abc", "note": "x" * 1000})
        self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
