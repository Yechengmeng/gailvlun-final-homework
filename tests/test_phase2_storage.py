from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from backend.storage import Store


class Phase2StorageTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "sessions.sqlite3"
        self.now = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
        self.store = Store(self.path, clock=lambda: self.now)
        self.session = self.store.create_session("multi")["id"]

    def attempt(self, run, correct, used_hint=False, confidence=0.8, causes=None, knowledge="bayes"):
        return self.store.record_attempt(
            self.session, run, knowledge, correct, used_hint, confidence,
            [{"step": 1, "correct": correct}], causes or [], answer={"result": "1/4"},
            variant_id="new-evidence",
        )

    def test_reopened_store_roundtrips_session_messages_trace_and_diagnosis(self):
        session = self.session
        message = self.store.add_message(session, "student", {"步骤": ["1/4"]})
        self.store.add_trace(
            session, "run-a", "multi", "Verifier", "tool", {"n": 20}, {"n_eff": 10}, 1.25,
            tokens={"total_tokens": 20}, revision="核对分母",
        )
        self.store.add_trace(session, "run-b", "multi", "Planner", "route", {}, None, 0.5)
        diagnosis = {"first_error": 2, "causes": ["conditional_independence"]}
        self.store.save_diagnosis(session, "run-a", diagnosis)

        reopened = Store(self.path)
        self.assertEqual(reopened.get_session(session), self.store.list_sessions()[0])
        self.assertEqual(reopened.get_messages(session), [message])
        self.assertEqual(reopened.get_diagnosis(session, "run-a"), diagnosis)
        self.assertIsNone(reopened.get_diagnosis(session, "unknown"))
        self.assertEqual([entry["run_id"] for entry in reopened.get_trace(session)], ["run-a", "run-b"])
        first = reopened.get_trace(session, "run-a")[0]
        self.assertEqual(first["arguments"], {"n": 20})
        self.assertEqual(first["output"], {"n_eff": 10})
        self.assertEqual(first["tokens"], {"total_tokens": 20})
        self.assertEqual(first["revision"], "核对分母")

    def test_source_hint_progress_is_atomic_and_independent_of_variant(self):
        run = "hints"
        self.assertEqual(self.store.get_hint_level(self.session, run), 0)
        with ThreadPoolExecutor(max_workers=5) as pool:
            levels = list(pool.map(lambda _: self.store.advance_hint(self.session, run), range(8)))
        self.assertEqual(sorted(levels), [1, 2, 3, 4, 4, 4, 4, 4])
        self.assertEqual(self.store.get_hint_level(self.session, run), 4)
        self.assertTrue(self.attempt(run, True)["independent"])
        self.assertEqual(self.store.get_mastery("bayes")["count"], 1)

    def test_attempt_retries_are_idempotent_during_concurrent_updates(self):
        with ThreadPoolExecutor(max_workers=5) as pool:
            same = list(pool.map(lambda _: self.attempt("same-run", True), range(8)))
            list(pool.map(lambda run: self.attempt(f"wrong-{run}", False), range(4)))

        self.assertEqual(len({attempt["id"] for attempt in same}), 1)
        self.assertEqual(len(self.store.get_attempts(self.session)), 5)
        saved = same[0]
        self.assertEqual(saved["answer"], {"result": "1/4"})
        self.assertEqual(saved["variant_id"], "new-evidence")
        self.assertEqual(saved["step_results"], [{"step": 1, "correct": True}])
        mastery = self.store.get_mastery("bayes")
        self.assertEqual((mastery["alpha"], mastery["beta"], mastery["count"]), (2, 5, 5))

    def test_only_independent_graded_attempts_change_mastery_calibration_and_queue(self):
        prior = self.store.get_mastery("bayes")
        self.assertEqual((prior["alpha"], prior["beta"], prior["mean"], prior["count"]), (1, 1, 0.5, 0))
        self.assertAlmostEqual(prior["ci95"][0], 0.025)
        self.assertAlmostEqual(prior["ci95"][1], 0.975)
        self.assertFalse(self.attempt("helped", False, True, 0.95)["independent"])
        self.assertIsNone(self.attempt("unknown", None, False, 0.95)["correct"])
        self.assertEqual(self.store.get_mastery(), [])
        self.assertEqual(self.store.get_review_queue(), [])
        self.assertIsNone(self.store.get_calibration()["brier_score"])

        self.attempt("right", True, confidence=0.8)
        self.assertTrue(self.attempt("wrong", False, confidence=0.95)["high_confidence_wrong"])
        result = self.store.get_calibration()
        self.assertAlmostEqual(result["brier_score"], 0.47125)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["high_confidence_wrong_count"], 1)
        self.assertEqual(result["bins"], [
            {"confidence": 0.6, "count": 0, "actual": None},
            {"confidence": 0.8, "count": 1, "actual": 1.0},
            {"confidence": 0.95, "count": 1, "actual": 0.0},
        ])

    def test_review_schedule_advances_with_correct_streak_and_resets_on_wrong(self):
        for attempt_index, days in enumerate((1, 3, 7, 14, 14)):
            self.attempt(f"right-{attempt_index}", True)
            item = self.store.get_review_queue()[0]
            self.assertEqual(item["interval_days"], days)
            self.assertEqual(item["due_at"], (self.now + timedelta(days=days)).isoformat(timespec="microseconds"))
            self.now += timedelta(days=1)

        self.attempt("wrong", False, confidence=0.95, causes=["denominator"])
        item = self.store.get_review_queue()[0]
        self.assertEqual((item["interval_days"], item["streak"]), (1, 0))
        self.assertTrue(item["high_confidence_wrong"])

    def test_review_queue_prioritizes_due_day_then_repeated_causes_and_high_confidence(self):
        self.attempt("old", False, causes=["denominator"], knowledge="repeated")
        self.now += timedelta(days=1)
        self.attempt("due-earliest", False, knowledge="due-earliest")
        self.now += timedelta(days=1)
        self.attempt("first", False, knowledge="only-due")
        self.now += timedelta(hours=1)
        self.attempt("second", False, confidence=0.95, knowledge="high-confidence")
        self.now += timedelta(hours=1)
        self.attempt("third", False, causes=["denominator", "denominator"], knowledge="repeated")

        queue = self.store.get_review_queue()
        self.assertEqual([item["knowledge_id"] for item in queue], [
            "due-earliest", "repeated", "high-confidence", "only-due",
        ])
        self.assertEqual(queue[1]["recent_same_miss_count"], 2)
        self.now += timedelta(days=15)
        self.assertTrue(all(item["recent_same_miss_count"] == 0 for item in self.store.get_review_queue()))


if __name__ == "__main__":
    unittest.main()
