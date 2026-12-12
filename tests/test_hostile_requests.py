"""Requests that try to break the server: bad bodies, bad keys, odd headers and settings.

These complement test_api.py, which checks that well-formed requests work.
"""
import json
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from app import create_app
from app.db import connect

CONSENT = {"device_id": "8f3a21b4c5e67890", "consented": True,
           "consent_time_utc": "2026-10-21T12:00:00Z"}


class HostileTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "test.db")

    def tearDown(self):
        self.tmp.cleanup()

    def make_app(self, **kwargs):
        kwargs.setdefault("database_path", self.db_path)
        kwargs.setdefault("api_key", "")
        return create_app(**kwargs)

    def rows(self, sql, path=None):
        conn = sqlite3.connect(path or self.db_path)
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()


class ConsentBodyTest(HostileTestCase):
    def setUp(self):
        super().setUp()
        self.client = self.make_app().test_client()

    def post(self, body, **headers):
        data = body if isinstance(body, (str, bytes)) else json.dumps(body)
        return self.client.post("/consent", data=data, content_type="application/json",
                                headers=headers)

    def consent_count(self):
        return self.rows("SELECT COUNT(*) FROM consent_records")[0][0]

    def test_device_id_length_limit(self):
        self.assertEqual(self.post({**CONSENT, "device_id": "x" * 129}).status_code, 400)
        self.assertEqual(self.post({**CONSENT, "device_id": "x" * 128}).status_code, 200)
        self.assertEqual(self.rows("SELECT device_id FROM consent_records"), [("x" * 128,)])

    def test_device_id_with_unusual_characters_is_stored_exactly(self):
        for device_id in ("é😀", "a\u0000b", "'; DROP TABLE consent_records; --", " "):
            self.assertEqual(self.post({**CONSENT, "device_id": device_id}).status_code, 200,
                             repr(device_id))
        stored = {r[0] for r in self.rows("SELECT device_id FROM consent_records")}
        self.assertEqual(stored, {"é😀", "a\u0000b", "'; DROP TABLE consent_records; --", " "})

    def test_wrong_json_types_rejected(self):
        for overrides in ({"device_id": ["a"]}, {"device_id": {"a": 1}}, {"consented": 0},
                          {"consented": "false"}, {"consented": [True]},
                          {"consent_time_utc": ["2026-10-21T12:00:00Z"]},
                          {"consent_time_utc": 1.7e12}, {"consent_time_utc": True}):
            self.assertEqual(self.post({**CONSENT, **overrides}).status_code, 400, overrides)
        self.assertEqual(self.consent_count(), 0)

    def test_timestamps_that_are_not_iso_8601_rejected(self):
        for ts in ("", "2026-10-21", "12:00:00Z", "2026-02-30T12:00:00Z",
                   "2026-10-21T25:00:00Z", "2026-10-21T12:00:00+25:00", "now"):
            self.assertEqual(self.post({**CONSENT, "consent_time_utc": ts}).status_code, 400, ts)
        self.assertEqual(self.consent_count(), 0)

    def test_offsets_and_fractions_are_normalized_to_utc(self):
        self.post({**CONSENT, "consent_time_utc": "2026-10-21T23:30:00.123456+14:00"})
        self.assertEqual(self.rows("SELECT consent_time_utc FROM consent_records"),
                         [("2026-10-21T09:30:00.123456+00:00",)])

    def test_bodies_that_are_not_one_json_object_rejected(self):
        for data in ("null", "1", "true", "[{}]", "{}", '{"device_id": "a"', "﻿{}",
                     json.dumps(CONSENT) + json.dumps(CONSENT), b"\xff\xfe"):
            self.assertEqual(self.post(data).status_code, 400, data)
        self.assertEqual(self.consent_count(), 0)

    def test_deeply_nested_body_rejected_without_crashing(self):
        nested = "[" * 10000 + "]" * 10000
        self.assertEqual(self.post(nested).status_code, 400)
        r = self.post({**CONSENT, "extra": json.loads("[" * 200 + "]" * 200)})
        self.assertEqual(r.status_code, 200)  # unknown fields are ignored, however odd

    def test_body_is_read_whatever_the_content_type(self):
        r = self.client.post("/consent", data=json.dumps(CONSENT), content_type="text/plain")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.consent_count(), 1)

    def test_duplicate_json_keys_use_the_last_value(self):
        raw = ('{"device_id": "first", "device_id": "second", "consented": true,'
               ' "consent_time_utc": "2026-10-21T12:00:00Z"}')
        self.assertEqual(self.post(raw).status_code, 200)
        self.assertEqual(self.rows("SELECT device_id FROM consent_records"), [("second",)])

    def test_reused_idempotency_key_answers_without_saving_the_new_body(self):
        # A key names one request. A different body under the same key is treated as a retry
        # of the first request, so it isn't saved.
        self.assertEqual(self.post(CONSENT, **{"Idempotency-Key": "k"}).status_code, 200)
        r = self.post({**CONSENT, "device_id": "other-device"}, **{"Idempotency-Key": "k"})
        self.assertEqual((r.status_code, r.json), (200, {"success": True}))
        self.assertEqual(self.rows("SELECT device_id FROM consent_records"),
                         [("8f3a21b4c5e67890",)])

    def test_empty_idempotency_key_is_ignored(self):
        self.post(CONSENT, **{"Idempotency-Key": ""})
        self.post({**CONSENT, "device_id": "other"}, **{"Idempotency-Key": ""})
        self.assertEqual(self.consent_count(), 2)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM idempotency_keys")[0][0], 0)

    def test_invalid_body_does_not_store_its_key(self):
        self.post({**CONSENT, "consented": "yes"}, **{"Idempotency-Key": "k"})
        self.assertEqual(self.rows("SELECT COUNT(*) FROM idempotency_keys")[0][0], 0)

    def test_withdrawn_then_given_consent_both_saved(self):
        # Only "consented: true" is limited to one per device.
        for consented in (False, False, True):
            self.assertEqual(self.post({**CONSENT, "consented": consented}).status_code, 200)
        self.assertEqual(self.rows("SELECT consented FROM consent_records ORDER BY id"),
                         [(0,), (0,), (1,)])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM error_reports")[0][0], 0)

    def test_wrong_method_rejected(self):
        self.assertEqual(self.client.get("/consent").status_code, 405)
        self.assertEqual(self.client.put("/consent", json=CONSENT).status_code, 405)
        self.assertEqual(self.consent_count(), 0)


class ErrorReportTest(HostileTestCase):
    def setUp(self):
        super().setUp()
        self.client = self.make_app().test_client()

    def bodies(self):
        return [r[0] for r in self.rows("SELECT body FROM error_reports ORDER BY id")]

    def test_bytes_that_are_not_utf8_are_stored_not_rejected(self):
        r = self.client.post("/error", data=b"bad \xff\xfe bytes")
        self.assertEqual(r.status_code, 200)
        [body] = self.bodies()
        self.assertTrue(body.startswith("bad ") and body.endswith(" bytes"), body)

    def test_sql_and_html_stored_verbatim(self):
        payloads = ["'); DELETE FROM error_reports; --", "<script>alert(1)</script>", "\u0000"]
        for payload in payloads:
            self.assertEqual(self.client.post("/error", data=payload).status_code, 200)
        self.assertEqual(self.bodies(), payloads)

    def test_same_key_with_different_body_keeps_the_first(self):
        self.client.post("/error", data="first", headers={"Idempotency-Key": "k"})
        self.client.post("/error", data="second", headers={"Idempotency-Key": "k"})
        self.assertEqual(self.bodies(), ["first"])

    def test_error_and_consent_keys_are_separate(self):
        # /error keeps its keys in error_reports, /consent in idempotency_keys.
        self.client.post("/error", data="x", headers={"Idempotency-Key": "shared"})
        r = self.client.post("/consent", json=CONSENT, headers={"Idempotency-Key": "shared"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM consent_records")[0][0], 1)


class ApiKeyTest(HostileTestCase):
    def setUp(self):
        super().setUp()
        self.client = self.make_app(api_key="secret").test_client()

    def status(self, key=None, path="/error", method="post"):
        headers = {} if key is None else {"X-API-Key": key}
        return getattr(self.client, method)(path, data="x", headers=headers).status_code

    def test_near_miss_keys_rejected(self):
        for key in ("", "Secret", "secret ", " secret", "secre", "secrett", "secret\t",
                    "c2VjcmV0", "Bearer secret", "sécret"):
            self.assertEqual(self.status(key), 401, repr(key))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM error_reports")[0][0], 0)

    def test_header_name_is_case_insensitive(self):
        r = self.client.post("/error", data="x", headers={"x-api-key": "secret"})
        self.assertEqual(r.status_code, 200)

    def test_key_in_query_string_is_not_accepted(self):
        self.assertEqual(self.client.post("/error?X-API-Key=secret", data="x").status_code, 401)

    def test_unknown_paths_need_the_key_too(self):
        # Without the key, a caller can't learn which paths exist.
        self.assertEqual(self.status(path="/nope"), 401)
        self.assertEqual(self.status(key="secret", path="/nope"), 404)

    def test_only_the_exact_health_path_is_open(self):
        self.assertEqual(self.status(path="/health", method="get"), 200)
        self.assertEqual(self.status(path="/health/", method="get"), 401)
        self.assertEqual(self.status(path="/healthz", method="get"), 401)

    def test_rejected_request_writes_nothing(self):
        self.client.post("/consent", json=CONSENT, headers={"Idempotency-Key": "k"})
        self.assertEqual(self.rows("SELECT COUNT(*) FROM consent_records")[0][0], 0)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM idempotency_keys")[0][0], 0)

    def test_non_ascii_server_key(self):
        client = self.make_app(database_path=os.path.join(self.tmp.name, "u.db"),
                               api_key="clé").test_client()
        self.assertEqual(client.post("/error", data="x", headers={"X-API-Key": "cle"}).status_code,
                         401)


class AdminBackupTest(HostileTestCase):
    def setUp(self):
        super().setUp()
        self.client = self.make_app(api_key="secret", admin_key="admin").test_client()

    def test_api_key_does_not_open_the_backup(self):
        self.assertEqual(self.client.get("/admin/backup", headers={"X-API-Key": "secret"}).status_code,
                         401)
        self.assertEqual(self.client.get("/admin/backup", headers={"X-Admin-Key": "secret"}).status_code,
                         401)

    def test_near_miss_admin_keys_rejected(self):
        for key in ("", "Admin", "admin ", "admi", "adminn"):
            r = self.client.get("/admin/backup", headers={"X-Admin-Key": key})
            self.assertEqual(r.status_code, 401, repr(key))

    def test_other_admin_paths_need_no_api_key_but_do_not_exist(self):
        self.assertEqual(self.client.get("/admin/other").status_code, 404)

    def test_backup_is_a_complete_copy_with_every_table(self):
        self.client.post("/consent", json=CONSENT,
                         headers={"X-API-Key": "secret", "Idempotency-Key": "k"})
        r = self.client.get("/admin/backup", headers={"X-Admin-Key": "admin"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("attachment", r.headers["Content-Disposition"])
        self.assertTrue(r.data.startswith(b"SQLite format 3\x00"))
        path = os.path.join(self.tmp.name, "copy.db")
        with open(path, "wb") as f:
            f.write(r.data)
        r.close()
        self.assertEqual(self.rows("PRAGMA integrity_check", path), [("ok",)])
        self.assertEqual(self.rows("SELECT device_id FROM consent_records", path),
                         [("8f3a21b4c5e67890",)])
        self.assertEqual(self.rows("SELECT key FROM idempotency_keys", path), [("k",)])


class StorageSettingsTest(HostileTestCase):
    def test_unknown_journal_mode_refuses_to_start(self):
        for mode in ("MEMORY", "OFF", "wal; DROP TABLE x", ""):
            with mock.patch.dict(os.environ, {"SQLITE_JOURNAL_MODE": mode}):
                with self.assertRaises(ValueError, msg=mode):
                    self.make_app()

    def test_wal_mode_in_any_case(self):
        with mock.patch.dict(os.environ, {"SQLITE_JOURNAL_MODE": "wal"}):
            app = self.make_app()
            self.assertEqual(app.test_client().post("/consent", json=CONSENT).status_code, 200)
            conn = connect(self.db_path)
            self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            conn.close()

    def test_missing_directories_are_created(self):
        path = os.path.join(self.tmp.name, "a", "b", "c", "jitai.db")
        client = self.make_app(database_path=path).test_client()
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertTrue(os.path.exists(path))

    def test_restart_keeps_data_and_rules(self):
        self.make_app().test_client().post("/consent", json=CONSENT)
        # Starting again over the same file must not wipe it or drop the one-consent rule.
        client = self.make_app().test_client()
        self.assertEqual(client.post("/consent", json=CONSENT).status_code, 200)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM consent_records")[0][0], 1)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM error_reports")[0][0], 1)

    def test_settings_come_from_the_environment(self):
        env = {"DATABASE_PATH": os.path.join(self.tmp.name, "env.db"),
               "JITAI_API_KEY": "from-env", "ADMIN_KEY": "admin-env"}
        with mock.patch.dict(os.environ, env):
            client = create_app().test_client()
        self.assertEqual(client.post("/error", data="x").status_code, 401)
        self.assertEqual(client.post("/error", data="x", headers={"X-API-Key": "from-env"}).status_code,
                         200)
        r = client.get("/admin/backup", headers={"X-Admin-Key": "admin-env"})
        self.assertEqual(r.status_code, 200)
        r.close()
        self.assertTrue(os.path.exists(env["DATABASE_PATH"]))


if __name__ == "__main__":
    unittest.main()
