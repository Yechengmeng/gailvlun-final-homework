from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.practice import build_practice_router
from backend.storage import Store
from backend.tools.dual_verify import verify_case


QUIZZES = "/api/practice/quizzes"
CORRECT = {
    "screening": {"joint": "20%", "total": "0.35", "posterior": "8/14"},
    "sample-variance": {"mean": "4", "squares": "8", "denominator": "2", "variance": "4"},
    "sampling-model": {"model": "hypergeom", "favorable": "15", "probability": "5/22"},
    "normal-test": {"critical": "1.960", "pvalue": "0.0456", "decision": "reject"},
    "reused-alarm": {"intersection": "first", "product": "no", "posterior": "3/7"},
    "mean-unknown": {"distribution": "t", "df": "3", "lower": "6.818", "upper": "13.182"},
}


class Phase4QuizTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.now = datetime(2026, 11, 28, 12, tzinfo=timezone.utc)
        self.store = Store(Path(directory.name) / "quiz.db", clock=lambda: self.now)
        app = FastAPI()
        app.include_router(build_practice_router(self.store))
        self.client = TestClient(app, raise_server_exceptions=False)
        self.addCleanup(self.client.close)

    def start(self, count=4):
        response = self.client.post(QUIZZES, json={"count": count})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def submit(self, quiz, answers):
        return self.client.post(f"{QUIZZES}/{quiz['id']}/submit", json={"responses": answers})

    def make_due(self, *knowledge_ids):
        self.now -= timedelta(days=3)
        session = self.store.create_session("multi")
        for item in knowledge_ids:
            self.store.record_attempt(session["id"], item, item, True, False, .8, [], [])
        self.now += timedelta(days=3)

    def test_starts_a_15_minute_quiz_without_leaking_keys_or_refs(self):
        quiz = self.start()
        self.assertEqual([question["id"] for question in quiz["questions"]], list(CORRECT)[:4])
        self.assertEqual(datetime.fromisoformat(quiz["deadline_at"]) - self.now, timedelta(minutes=15))
        self.assertEqual(sum(question["max_points"] for question in quiz["questions"]), 20)
        self.assertEqual(quiz["status"], "active")
        self.assertIsNone(quiz["results"])
        self.assertTrue(all("expected" not in step and "reference" not in step
                            for question in quiz["questions"] for step in question["steps"]))
        again = self.client.post(QUIZZES, json={"count": 3})
        self.assertEqual(again.status_code, 200)
        self.assertEqual(again.json()["id"], quiz["id"])
        self.assertEqual(len(self.client.get(QUIZZES).json()["quizzes"]), 1)

    def test_targets_a_due_or_repeated_high_confidence_wrong_knowledge_point(self):
        session = self.store.create_session("multi")
        self.now -= timedelta(days=3)
        self.store.record_attempt(session["id"], "earlier", "mean-ci-known-variance",
                                  True, False, .8, [], [])
        self.now += timedelta(days=3)
        for suffix in "AB":
            self.store.record_attempt(session["id"], "later" + suffix, "theorem-6.4.2",
                                      False, False, .95, [], ["wrong_degrees_of_freedom"])
        quiz = self.start(3)
        self.assertEqual([question["id"] for question in quiz["questions"]],
                         ["mean-known", "variance-distribution", "screening"])

    def test_grade_updates_beta_queue_and_brier_once(self):
        quiz = self.start(3)
        answers = {key: {"answers": CORRECT[key], "confidence": .8}
                   for key in ("screening", "sample-variance", "sampling-model")}
        answers["sampling-model"] = {"answers": {"model": "binomial", "favorable": "15"}, "confidence": .95}
        missing = self.submit(quiz, {"screening": answers["screening"]})
        self.assertEqual(missing.status_code, 422)
        self.assertEqual(self.store.get_attempts(), [])
        response = self.submit(quiz, answers)
        self.assertEqual(response.status_code, 200, response.text)
        scored = response.json()
        self.assertEqual(scored["status"], "submitted")
        self.assertEqual(scored["points"], 12)
        results = {row["question_id"]: row for row in scored["results"]}
        sampling = results["sampling-model"]
        self.assertEqual([step["earned"] for step in sampling["steps"]], [0, 2, 0])
        self.assertTrue(all(step["reference"]["verified"] is True
                            for row in results.values() for step in row["steps"]))
        self.assertEqual(sampling["steps"][1]["reference"]["pdf_page"], 68)
        self.assertEqual(self.store.get_mastery("definition-2.1.1")["alpha"], 2)
        self.assertEqual(self.store.get_mastery("distribution-hypergeometric")["beta"], 2)
        self.assertAlmostEqual(self.store.get_calibration()["brier_score"], .3275)
        self.assertEqual(self.store.get_calibration()["high_confidence_wrong_count"], 1)
        queue = {row["knowledge_id"]: row for row in self.store.get_review_queue()}
        self.assertTrue(queue["distribution-hypergeometric"]["high_confidence_wrong"])
        self.assertIn("sampling_binomial", queue["distribution-hypergeometric"]["wrong_causes"])
        self.assertEqual(self.submit(quiz, answers).json()["points"], 12)
        self.assertEqual(len(self.store.get_attempts()), 3)
        self.assertEqual(self.store.list_sessions(), [])

    def test_expiry_grades_saved_draft_and_never_invents_confidence(self):
        quiz = self.start(3)
        path = f"{QUIZZES}/{quiz['id']}"
        draft = {"screening": {"answers": {"joint": "1/5"}}}
        saved = self.client.patch(path, json={"responses": draft})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json()["responses"]["screening"]["answers"], draft["screening"]["answers"])
        self.now += timedelta(minutes=15)
        late = self.client.patch(path, json={"responses": {
            "screening": {"answers": CORRECT["screening"], "confidence": .95},
        }}).json()
        self.assertEqual(late["status"], "expired")
        self.assertEqual(late["points"], 1)
        self.assertEqual(self.store.get_mastery("definition-2.1.1")["beta"], 2)
        self.assertEqual(self.store.get_mastery("definition-6.4.2")["count"], 0)
        self.assertEqual(self.store.get_calibration()["count"], 0)
        screening = next(row for row in self.store.get_attempts() if row["run_id"] == "screening")
        self.assertEqual(screening["wrong_causes"], [])
        self.assertEqual(self.client.get(path).json()["points"], 1)
        self.assertEqual(len(self.store.get_attempts()), 3)

    def test_invalid_steps_do_not_overwrite_saved_draft(self):
        quiz = self.start(3)
        path = f"{QUIZZES}/{quiz['id']}"
        for responses in ({"unknown": {"answers": {}}}, {"screening": {"answers": {"unknown": "1"}}},
                          {"screening": {"answers": {"joint": "1" * 81}}}):
            self.assertEqual(self.client.patch(path, json={"responses": responses}).status_code, 422)
        self.assertEqual(self.client.get(path).json()["responses"], {})

    def test_draft_edits_from_two_tabs_merge_by_question_and_step(self):
        quiz = self.start(3)
        path = f"{QUIZZES}/{quiz['id']}"
        patches = (
            {"screening": {"confidence": .8, "answers": {"joint": "1/5"}}},
            {"sample-variance": {"confidence": .95, "answers": CORRECT["sample-variance"]}},
            {"screening": {"answers": {"total": "7/20", "posterior": "4/7"}}},
        )
        for changes in patches:
            response = self.client.patch(path, json={"responses": changes})
            self.assertEqual(response.status_code, 200, response.text)
        saved = self.client.get(path).json()["responses"]
        self.assertEqual(saved["screening"], {
            "confidence": .8, "answers": {"joint": "1/5", "total": "7/20", "posterior": "4/7"},
        })
        self.assertEqual(saved["sample-variance"], patches[1]["sample-variance"])
        result = self.submit(quiz, {"sampling-model": {"confidence": .8, "answers": CORRECT["sampling-model"]}})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["points"], 15)

    def test_an_arithmetic_miss_does_not_claim_a_wrong_variance_denominator(self):
        quiz = self.start(3)
        sample = CORRECT["sample-variance"] | {"mean": "5"}
        result = self.submit(quiz, {"screening": {"confidence": .8}, "sampling-model": {"confidence": .8},
                                    "sample-variance": {"confidence": .95, "answers": sample}})
        self.assertEqual(result.status_code, 200, result.text)
        record = next(row for row in self.store.get_attempts() if row["run_id"] == "sample-variance")
        self.assertFalse(record["correct"])
        self.assertEqual(record["wrong_causes"], [])

    def test_sqlite_failure_rolls_back_entire_quiz(self):
        quiz = self.start(3)
        answers = {question["id"]: {"answers": CORRECT[question["id"]], "confidence": .8}
                   for question in quiz["questions"]}
        with closing(sqlite3.connect(self.store.path)) as connection, connection:
            connection.execute("""CREATE TRIGGER fail_second BEFORE INSERT ON attempts
                WHEN NEW.knowledge_id = 'definition-6.4.2'
                BEGIN SELECT RAISE(ABORT, 'forced test failure'); END;""")
        self.assertEqual(self.submit(quiz, answers).status_code, 500)
        self.assertEqual(self.store.get_attempts(), [])
        self.assertEqual(self.store.get_mastery(), [])
        self.assertEqual(self.client.get(f"{QUIZZES}/{quiz['id']}").json()["status"], "active")
        with closing(sqlite3.connect(self.store.path)) as connection, connection:
            connection.execute("DROP TRIGGER fail_second")
        self.assertEqual(self.submit(quiz, answers).json()["points"], 15)
        self.assertEqual(len(self.store.get_attempts()), 3)
        self.assertEqual(self.client.get(QUIZZES).json()["quizzes"][0]["status"], "submitted")

    def test_bayes_microquiz_also_passes_independent_simulation(self):
        self.make_due("definition-2.1.1", "definition-2.4.1")
        quiz = self.start(3)
        scored = self.submit(quiz, {question["id"]: {
            "answers": CORRECT[question["id"]], "confidence": .8,
        } for question in quiz["questions"]}).json()
        bounds = (("bayes_2_3_2", .25, .8, .2), ("reused_alarm", .2, .75, .25))
        scored_by_id = {question["question_id"]: question for question in scored["results"]}
        for question_id, (case, prior, sensitivity, false_positive_rate) in zip(("screening", "reused-alarm"), bounds, strict=True):
            result = verify_case(case, 100_000, parameters={"prior": prior, "sensitivity": sensitivity,
                                                            "false_positive_rate": false_positive_rate})
            self.assertEqual(result["badge"], "模拟与理论相容")
            self.assertEqual(result["analytic_answer"]["exact_probability"],
                             scored_by_id[question_id]["steps"][-1]["expected"])

    def test_mean_interval_bank_uses_given_quantiles_and_matches_simulation(self):
        self.make_due("mean-ci-unknown-variance")
        quiz = self.start()
        unknown = next(question for question in quiz["questions"] if question["id"] == "mean-unknown")
        self.assertIn("3.182", unknown["stem"])
        scored = self.submit(quiz, {question["id"]: {"answers": CORRECT[question["id"]], "confidence": .8}
                                    for question in quiz["questions"]}).json()
        result = next(item for item in scored["results"] if item["question_id"] == "mean-unknown")
        steps = {step["id"]: step for step in result["steps"]}
        self.assertEqual(steps["lower"]["expected"], "6.818")
        self.assertEqual(steps["lower"]["points"], steps["upper"]["points"])
        self.assertEqual(scored["points"], 20)
        result = verify_case("ci_7_2_2", 100_000, parameters={
            "observations": [7, 11, 11, 11], "confidence": .95, "critical": 3.182,
        })
        self.assertEqual(result["badge"], "模拟与理论相容")
        self.assertAlmostEqual(result["analytic_answer"]["interval"][0], float(steps["lower"]["expected"]))
        self.assertAlmostEqual(result["analytic_answer"]["interval"][1], float(steps["upper"]["expected"]))
