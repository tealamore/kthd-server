"""Run with: python -m unittest discover tests"""
import os
import tempfile
import unittest

from app import create_app


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(database_path=os.path.join(self.tmp.name, "test.db"), api_key="")
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    # --- error ---
    def error_rows(self):
        import sqlite3
        conn = sqlite3.connect(self.app.config["DATABASE_PATH"])
        rows = conn.execute("SELECT idempotency_key, body FROM error_reports ORDER BY id").fetchall()
        conn.close()
        return rows

    def test_error_stores_raw_body(self):
        raw = '{"device_id": "8f3a21b4c5e67890", "endpoint": "POST /reward", "http_status": 400}'
        r = self.client.post("/error", data=raw, content_type="application/json",
                             headers={"Idempotency-Key": "k1"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json, {"success": True})
        self.assertEqual(self.error_rows(), [("k1", raw)])

    def test_error_accepts_anything(self):
        self.assertEqual(self.client.post("/error", data="not json").status_code, 200)
        self.assertEqual(self.client.post("/error").status_code, 200)
        self.assertEqual([b for _, b in self.error_rows()], ["not json", ""])

    def test_error_duplicate_idempotency_key_stored_once(self):
        for _ in range(2):
            r = self.client.post("/error", json={"a": 1}, headers={"Idempotency-Key": "same"})
            self.assertEqual(r.status_code, 200)
        self.assertEqual(len(self.error_rows()), 1)

    # --- auth ---
    def test_api_key(self):
        app = create_app(database_path=os.path.join(self.tmp.name, "auth.db"), api_key="secret")
        c = app.test_client()
        self.assertEqual(c.get("/health").status_code, 200)
        self.assertEqual(c.post("/error", data="x").status_code, 401)
        self.assertEqual(c.post("/error", data="x", headers={"X-API-Key": "wrong"}).status_code, 401)
        self.assertEqual(c.post("/error", data="x", headers={"X-API-Key": "secret"}).status_code, 200)

    # --- storage ---
    def test_journal_mode_defaults_to_delete(self):
        from app.db import connect
        conn = connect(self.app.config["DATABASE_PATH"])
        self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "delete")
        self.assertEqual(conn.execute("PRAGMA synchronous").fetchone()[0], 2)  # FULL
        conn.close()

    # --- backup ---
    def test_backup(self):
        import sqlite3
        app = create_app(database_path=os.path.join(self.tmp.name, "b.db"), api_key="secret",
                         admin_key="admin")
        c = app.test_client()
        c.post("/error", data="boom", headers={"X-API-Key": "secret"})
        self.assertEqual(c.get("/admin/backup").status_code, 401)
        self.assertEqual(c.get("/admin/backup", headers={"X-Admin-Key": "wrong"}).status_code, 401)
        r = c.get("/admin/backup", headers={"X-Admin-Key": "admin"})
        self.assertEqual(r.status_code, 200)
        path = os.path.join(self.tmp.name, "downloaded.db")
        with open(path, "wb") as f:
            f.write(r.data)
        r.close()
        conn = sqlite3.connect(path)
        self.assertEqual(conn.execute("SELECT body FROM error_reports").fetchall(), [("boom",)])
        conn.close()

    def test_backup_off_without_admin_key(self):
        self.assertEqual(self.client.get("/admin/backup").status_code, 404)


if __name__ == "__main__":
    unittest.main()
