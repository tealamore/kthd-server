"""POST /task (CONTRACT.md, *Record a Completed Task*)."""
import json
import os
import sqlite3
import tempfile
import unittest

from app import create_app

DEVICE = "8f3a21b4c5e67890"
TASK = {
    "device_id": DEVICE,
    "task_id": 101,
    "task_name": "Write chapter 2 \u2014 methods",
    "focused_task": True,
    "started_at": 1700000000000,
    "completed_at": 1700001800500,
    "app_category_seconds": {"PRODUCTIVITY": 1260, "SOCIAL": 300, "UNDEFINED": 45},
}


class TaskTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.db")
        self.app = create_app(database_path=self.path, api_key="")
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def post(self, body=None, key=None, **overrides):
        body = {**TASK, **overrides} if body is None else body
        headers = {"Idempotency-Key": key} if key else {}
        return self.client.post("/task", json=body, headers=headers)

    def rows(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM tasks ORDER BY id")]
        conn.close()
        return rows

    def test_task_saved_with_duration(self):
        r = self.post(key="t1")
        self.assertEqual((r.status_code, r.json), (200, {"success": True}))
        [row] = self.rows()
        self.assertEqual(row["device_id"], DEVICE)
        self.assertEqual(row["task_id"], 101)
        self.assertEqual(row["task_name"], "Write chapter 2 \u2014 methods")
        self.assertEqual(row["focused_task"], 1)
        self.assertEqual((row["started_at"], row["completed_at"]), (1700000000000, 1700001800500))
        self.assertEqual(row["duration_sec"], 1800)  # 1,800.5 s, rounded down
        self.assertEqual(json.loads(row["app_category_seconds"]),
                         {"PRODUCTIVITY": 1260, "SOCIAL": 300, "UNDEFINED": 45})
        self.assertTrue(row["received_at"])

    def test_unfocused_task_and_no_app_use(self):
        self.assertEqual(self.post(focused_task=False, app_category_seconds={}).status_code, 200)
        [row] = self.rows()
        self.assertEqual((row["focused_task"], json.loads(row["app_category_seconds"])), (0, {}))

    def test_retry_with_same_key_saves_once(self):
        first = self.post(key="same")
        second = self.post(key="same")
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertEqual(len(self.rows()), 1)

    def test_same_task_under_a_new_key_saves_once(self):
        self.post(key="a")
        self.assertEqual(self.post(key="b").status_code, 200)
        self.assertEqual(len(self.rows()), 1)

    def test_reused_task_id_after_reinstall_is_a_new_task(self):
        self.post(key="a")
        self.post(key="b", started_at=1800000000000, completed_at=1800000060000)
        self.assertEqual([r["task_id"] for r in self.rows()], [101, 101])

    def test_ends_before_it_starts_rejected(self):
        r = self.post(completed_at=TASK["started_at"] - 1)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.rows(), [])

    def test_zero_length_task_accepted(self):
        self.assertEqual(self.post(completed_at=TASK["started_at"]).status_code, 200)
        self.assertEqual(self.rows()[0]["duration_sec"], 0)

    def test_missing_fields_rejected(self):
        for field in TASK:
            body = {k: v for k, v in TASK.items() if k != field}
            self.assertEqual(self.post(body).status_code, 400, field)
        self.assertEqual(self.rows(), [])

    def test_wrong_types_rejected(self):
        for field, value in [("focused_task", "true"), ("task_id", "101"), ("started_at", -1),
                             ("app_category_seconds", {"SOCIAL": -5}),
                             ("app_category_seconds", {"SOCIAL": "300"}),
                             ("app_category_seconds", {"": 5}),
                             ("app_category_seconds", [1, 2])]:
            self.assertEqual(self.post(**{field: value}).status_code, 400, (field, value))
        self.assertEqual(self.rows(), [])

    def test_task_name_length(self):
        self.assertEqual(self.post(task_name="").status_code, 200)
        self.assertEqual(self.post(task_name="x" * 500, started_at=2).status_code, 200)
        self.assertEqual(self.post(task_name="x" * 501, started_at=3).status_code, 400)
        self.assertEqual(self.post(task_name=None, started_at=4).status_code, 400)

    def test_too_many_categories_rejected(self):
        many = {f"C{n}": 1 for n in range(65)}
        self.assertEqual(self.post(app_category_seconds=many).status_code, 400)
        self.assertEqual(self.post(app_category_seconds=dict(list(many.items())[:64])).status_code, 200)

    def test_extra_fields_ignored(self):
        self.assertEqual(self.post(new_field="x").status_code, 200)

    def test_api_key_required(self):
        app = create_app(database_path=self.path, api_key="secret")
        c = app.test_client()
        self.assertEqual(c.post("/task", json=TASK).status_code, 401)
        self.assertEqual(c.post("/task", json=TASK, headers={"X-API-Key": "secret"}).status_code, 200)

    def test_participant_delete_removes_their_tasks_only(self):
        self.post(key="a")
        self.post(key="b", device_id="0000aaaa1111bbbb")
        r = self.client.post("/participant/delete", json={"device_id": DEVICE})
        self.assertEqual(r.status_code, 200)
        self.assertEqual([row["device_id"] for row in self.rows()], ["0000aaaa1111bbbb"])


if __name__ == "__main__":
    unittest.main()
