from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.exam import build_exam_router
from backend.exam_pdf import build_exam_pdf_router
from backend.handwritten_exam import build_handwritten_exam_router
from backend.practice import build_practice_router
from backend.storage import Store


BASES = {"exam": "/api/practice/exams", "quiz": "/api/practice/quizzes"}


class ExamTimerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "timer.db"
        self.now = datetime(2026, 11, 28, 12, tzinfo=timezone.utc)
        self.client = self.client_for_database()

    def client_for_database(self):
        store = Store(self.path, clock=lambda: self.now)
        app = FastAPI()
        app.include_router(build_exam_router(store))
        app.include_router(build_practice_router(store))
        app.include_router(build_handwritten_exam_router(store, None))
        app.include_router(build_exam_pdf_router(store))
        client = TestClient(app)
        self.addCleanup(client.close)
        return client

    def start(self, kind, **body):
        if kind == "exam":
            body.setdefault("seed", 19)
        response = self.client.post(BASES[kind], json=body)
        self.assertEqual(response.status_code, 201, response.text)
        assessment = response.json()
        return BASES[kind] + "/" + assessment["id"], assessment

    def submit(self, kind, path, assessment):
        responses = {row["id"]: {"confidence": 0.8} for row in assessment["questions"]} if kind == "quiz" else {}
        response = self.client.post(path + "/submit", json={"responses": responses})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_custom_lengths_and_strict_bounds(self):
        for kind, minutes, invalid in [("exam", 90, 14), ("quiz", 25, 121)]:
            with self.subTest(kind=kind):
                for value in (str(minutes), invalid):
                    self.assertEqual(self.client.post(BASES[kind], json={"duration_minutes": value}).status_code, 422)
                path, started = self.start(kind, duration_minutes=minutes)
                self.assertEqual(started["duration_minutes"], minutes)
                self.assertEqual(started["remaining_seconds"], minutes * 60)
                self.assertEqual(datetime.fromisoformat(started["deadline_at"]) - self.now, timedelta(minutes=minutes))
                retry = self.client.post(BASES[kind], json={"untimed": True})
                self.assertEqual(retry.status_code, 200)
                self.assertEqual(retry.json()["id"], started["id"])
                self.assertFalse(retry.json()["untimed"])
                self.assertEqual(retry.json()["duration_minutes"], minutes)
                self.submit(kind, path, started)

    def test_untimed_does_not_expire_even_after_the_storage_horizon(self):
        for kind in BASES:
            with self.subTest(kind=kind):
                path, started = self.start(kind, untimed=True)
                self.assertTrue(started["untimed"])
                self.assertIsNone(started["remaining_seconds"])
                self.assertEqual(self.client.post(path + "/pause").status_code, 409)
                self.now += timedelta(days=367)
                other = "quiz" if kind == "exam" else "exam"
                self.assertEqual(self.client.post(BASES[other]).status_code, 409)
                self.assertEqual(self.client.get(path).json()["status"], "active")
                collection = self.client.get(BASES[kind]).json()
                self.assertTrue(next(iter(collection.values()))[0]["untimed"])
                self.assertEqual(self.submit(kind, path, started)["status"], "submitted")

    def test_pause_freezes_and_survives_restart_then_resumes_on_exact_deadline(self):
        for kind, minutes in [("quiz", 10), ("exam", 60)]:
            with self.subTest(kind=kind):
                path, started = self.start(kind, duration_minutes=minutes)
                self.now += timedelta(seconds=35, microseconds=250000)
                expected = minutes * 60 - 35
                response = self.client.post(path + "/pause")
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["remaining_seconds"], expected)
                self.assertEqual(datetime.fromisoformat(response.json()["deadline_at"]) - self.now, timedelta(days=365))
                self.now += timedelta(days=366)
                restarted = self.client_for_database()
                saved = restarted.get(path).json()
                self.assertEqual((saved["status"], saved["paused"], saved["remaining_seconds"]), ("active", True, expected))
                collection = restarted.get(BASES[kind]).json()
                self.assertEqual(next(iter(collection.values()))[0]["remaining_seconds"], expected)
                patch = restarted.patch(path, json={"responses": {}})
                self.assertEqual(patch.status_code, 409)
                self.assertIn("考试已暂停，请先继续计时再作答", patch.json()["detail"])
                resumed = restarted.post(path + "/resume").json()
                self.assertFalse(resumed["paused"])
                self.assertEqual(datetime.fromisoformat(resumed["deadline_at"]) - self.now, timedelta(seconds=expected))
                self.now += timedelta(seconds=expected)
                self.assertEqual(restarted.get(path).json()["status"], "expired")

    def test_paused_submit_is_atomic_and_paper_grade_finalizes_timer(self):
        quiz, started = self.start("quiz")
        self.client.post(quiz + "/pause")
        self.now += timedelta(seconds=60)
        self.assertEqual(self.client.post(quiz + "/submit", json={"responses": {}}).status_code, 422)
        self.assertTrue(self.client.get(quiz).json()["paused"])
        self.assertFalse(self.submit("quiz", quiz, started)["paused"])

        path, exam = self.start("exam", duration_minutes=90)
        mode = self.client.put(path + "/handwritten/mode", json={"enabled": True})
        self.assertEqual(mode.status_code, 200, mode.text)
        paused = self.client.post(path + "/pause").json()
        self.assertTrue(paused["paused"])
        self.assertTrue(paused["handwritten_mode"])
        self.now += timedelta(seconds=7, microseconds=250000)
        resumed = self.client.post(path + "/resume").json()
        self.assertFalse(resumed["paused"])
        self.client.post(path + "/pause")
        self.now += timedelta(seconds=20, microseconds=800000)
        grade = self.client.post(path + "/handwritten/grade", json={"questions": [
            {"question_id": "q1", "answers": {"answer": "15/32"}, "confidence": 0.8},
        ]})
        self.assertEqual(grade.status_code, 200, grade.text)
        self.assertEqual(grade.json()["duration_minutes"], 90)
        self.assertEqual(grade.json()["status"], "submitted")
        self.assertFalse(grade.json()["paused"])
        self.assertIsNone(grade.json()["remaining_seconds"])
        self.assertEqual(datetime.fromisoformat(grade.json()["deadline_at"]) - self.now, timedelta(minutes=90))
        with Store(self.path)._connection() as connection:
            timers = {row["kind"]: row for row in connection.execute("SELECT * FROM assessment_timers")}
        self.assertEqual(timers["quiz"]["total_paused_seconds"], 60)
        self.assertEqual(timers["exam"]["total_paused_seconds"], 27)
        self.assertIsNone(timers["exam"]["paused_at"])

    def test_exam_pdf_template_and_markdown_use_configured_timing(self):
        for options, label in [({"duration_minutes": 90}, "限时 90 分钟"), ({"untimed": True}, "不限时")]:
            with self.subTest(options=options):
                path, exam = self.start("exam", **options)
                self.assertIn(label, self.client.get(path + "/paper.pdf?format=html").text)
                self.submit("exam", path, exam)
                self.assertIn(label, self.client.get(path + "/answer.pdf?format=html").text)
                self.assertIn(label, self.client.get(path + "/export").text)

    def test_abort_removes_ungraded_assessments_and_releases_the_slot(self):
        for kind, options, paused, paper in (
            ("exam", {}, True, True),
            ("exam", {"duration_minutes": 15}, False, True),
            ("quiz", {}, True, False),
            ("quiz", {"untimed": True}, False, False),
        ):
            with self.subTest(kind=kind, paused=paused, paper=paper, **options):
                path, assessment = self.start(kind, **options)
                if paper:
                    self.assertEqual(self.client.put(path + "/handwritten/mode", json={"enabled": True}).status_code, 200)
                else:
                    first = assessment["questions"][0]
                    payload = {first["id"]: {"answers": {first["steps"][0]["id"]: "0"}, "confidence": 0.8}}
                    self.assertEqual(self.client.patch(path, json={"responses": payload}).status_code, 200)
                if paused:
                    self.assertEqual(self.client.post(path + "/pause").status_code, 200)
                self.now += timedelta(days=366)
                response = self.client.post(path + "/abort")
                self.assertEqual(response.status_code, 204, response.text)
                self.assertEqual(self.client.get(path).status_code, 404)
                self.assertEqual(next(iter(self.client.get(BASES[kind]).json().values())), [])
                with Store(self.path)._connection() as connection:
                    for table in ("assessment_timers", "exam_handwritten_submissions", "attempts", "mastery", "sessions"):
                        self.assertEqual(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0, table)

    def test_abort_rejects_submitted_and_expired_assessments(self):
        path, exam = self.start("exam")
        self.submit("exam", path, exam)
        conflict = self.client.post(path + "/abort")
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()["detail"], "已交卷的记录不能取消")
        self.assertEqual(self.client.get(path).json()["status"], "submitted")

        quiz_path, _ = self.start("quiz", duration_minutes=5)
        self.now += timedelta(minutes=5)
        store = Store(self.path)
        before = store.get_attempts()
        self.assertEqual(self.client.post(quiz_path + "/abort").status_code, 409)
        self.assertEqual(store.get_attempts(), before)
        self.assertEqual(self.client.get(quiz_path).json()["status"], "expired")
        self.assertEqual(self.client.post(quiz_path + "/abort").status_code, 409)
