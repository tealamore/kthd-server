"""Settings and guards around the database that only bite when someone gets them wrong.

The journal mode comes from an environment variable that is typed by hand on the host,
write_transaction has to be safe to enter with work still pending, and a policy bump must
not quietly run old bandits under new settings.
"""
import dataclasses
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from app import create_app
from app.db import connect, init_db, write_transaction
from tests.test_bandit import EXAMPLE


class JournalModeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.db")

    def tearDown(self):
        self.tmp.cleanup()

    def mode_of(self, conn):
        return conn.execute("PRAGMA journal_mode").fetchone()[0]

    def test_a_typo_in_the_journal_mode_stops_the_app_instead_of_running_unsafely(self):
        for bad in ("bogus", "MEMORY", "OFF", "WAL; DROP TABLE observations", ""):
            with self.subTest(bad=bad), mock.patch.dict(os.environ, {"SQLITE_JOURNAL_MODE": bad}):
                with self.assertRaises(ValueError):
                    connect(self.path)

    def test_the_mode_is_case_insensitive(self):
        with mock.patch.dict(os.environ, {"SQLITE_JOURNAL_MODE": "wal"}):
            conn = connect(self.path)
        self.assertEqual(self.mode_of(conn), "wal")
        conn.close()

    def test_without_the_variable_the_network_disk_safe_mode_is_used(self):
        env = {k: v for k, v in os.environ.items() if k != "SQLITE_JOURNAL_MODE"}
        with mock.patch.dict(os.environ, env, clear=True):
            conn = connect(self.path)
        self.assertEqual(self.mode_of(conn), "delete")
        self.assertEqual(conn.execute("PRAGMA synchronous").fetchone()[0], 2)  # FULL
        self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        conn.close()

    def test_a_bad_mode_also_stops_create_app(self):
        with mock.patch.dict(os.environ, {"SQLITE_JOURNAL_MODE": "truncate"}):
            with self.assertRaises(ValueError):
                create_app(database_path=self.path, api_key="")


class WriteTransactionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.db")
        init_db(self.path)
        self.conn = connect(self.path)
        self.conn.execute("CREATE TABLE t (x INTEGER PRIMARY KEY)")
        self.conn.commit()

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def rows(self):
        other = sqlite3.connect(self.path)
        rows = [r[0] for r in other.execute("SELECT x FROM t ORDER BY x")]
        other.close()
        return rows

    def test_work_already_pending_is_committed_before_the_lock_is_taken(self):
        # Python's sqlite3 opens a transaction on the first INSERT, and BEGIN IMMEDIATE
        # inside it would fail. The pending write is committed first, so it survives
        # even when the block itself fails.
        self.conn.execute("INSERT INTO t VALUES (1)")
        self.assertTrue(self.conn.in_transaction)
        with self.assertRaises(RuntimeError):
            with write_transaction(self.conn):
                self.conn.execute("INSERT INTO t VALUES (2)")
                raise RuntimeError("boom")
        self.assertEqual(self.rows(), [1])

    def test_a_failing_block_leaves_nothing_behind_and_the_error_reaches_the_caller(self):
        with self.assertRaises(sqlite3.IntegrityError):
            with write_transaction(self.conn):
                self.conn.execute("INSERT INTO t VALUES (5)")
                self.conn.execute("INSERT INTO t VALUES (5)")
        self.assertEqual(self.rows(), [])
        self.assertFalse(self.conn.in_transaction)

    def test_even_an_interrupt_rolls_back(self):
        with self.assertRaises(KeyboardInterrupt):
            with write_transaction(self.conn):
                self.conn.execute("INSERT INTO t VALUES (7)")
                raise KeyboardInterrupt
        self.assertEqual(self.rows(), [])

    def test_the_connection_is_usable_again_after_a_rollback(self):
        with self.assertRaises(RuntimeError):
            with write_transaction(self.conn):
                raise RuntimeError
        with write_transaction(self.conn):
            self.conn.execute("INSERT INTO t VALUES (9)")
        self.assertEqual(self.rows(), [9])

    def test_other_writers_wait_for_the_block(self):
        other = sqlite3.connect(self.path, timeout=0)
        with write_transaction(self.conn):
            self.conn.execute("INSERT INTO t VALUES (3)")
            with self.assertRaises(sqlite3.OperationalError):  # database is locked
                other.execute("INSERT INTO t VALUES (4)")
        other.close()
        self.assertEqual(self.rows(), [3])


class PolicyVersionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_new_policy_version_refuses_to_run_on_bandits_built_under_the_old_one(self):
        create_app(database_path=self.path, api_key="", policy=EXAMPLE)
        bumped = dataclasses.replace(EXAMPLE, version=EXAMPLE.version + 1)
        with self.assertRaisesRegex(RuntimeError, "Bandits exist for policy_version"):
            create_app(database_path=self.path, api_key="", policy=bumped)

    def test_changing_the_policy_without_a_new_version_is_refused(self):
        create_app(database_path=self.path, api_key="", policy=EXAMPLE)
        changed = dataclasses.replace(EXAMPLE, alpha=0.7)
        with self.assertRaisesRegex(RuntimeError, "Bump POLICY_VERSION"):
            create_app(database_path=self.path, api_key="", policy=changed)

    def test_restarting_with_the_same_policy_is_fine(self):
        create_app(database_path=self.path, api_key="", policy=EXAMPLE)
        create_app(database_path=self.path, api_key="", policy=EXAMPLE)


if __name__ == "__main__":
    unittest.main()
