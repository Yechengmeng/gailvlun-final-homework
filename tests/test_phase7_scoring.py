import unittest
from math import e

from scripts.blind_hit_probbench import _decoded_batch, _payload
from scripts.hit_probbench import GROUPS, score_case, summarize_runs


def case(category, **reference):
    return {
        "id": category, "chain": 1, "category": category,
        "reference": {"first_error_line": None, "disposition": "correct", "answers": {},
                      "textbook_ids": ["theorem-2.3.1"], **reference},
    }


class BenchmarkScoringTests(unittest.TestCase):
    def test_blind_payload_excludes_topical_ids_and_reference_labels(self):
        question = case("alternative")
        question["public"] = {"problem": "题面", "steps": ["学生推导"], "answer_fields": []}
        public = _payload(question, "q1")
        self.assertEqual(public, {"id": "q1", "problem": "题面", "steps": [{"line": 1, "text": "学生推导"}]})
        labeled = _decoded_batch(
            '{"labels":[{"id":"q1","disposition":"correct","first_error_line":null,"verification_badge":null,"reason":"成立"}]}',
            [question],
        )
        self.assertEqual(set(labeled), {"alternative"})

    def test_numeric_answer_citation_and_first_line_each_have_their_own_denominator(self):
        question = case("wrong", disposition="wrong", first_error_line=2,
                        answers={"posterior": {"value": 0.25, "tolerance": 0.0001}})
        prediction = {"disposition": "wrong", "first_error_line": 2, "answers": {"posterior": "1/4"},
                      "citations": [{"id": "theorem-2.3.1", "printed_page": 34}, {"id": "theorem-2.3.1", "pdf_page": 34}]}
        score = score_case(question, prediction)
        self.assertTrue(score["composite"])
        self.assertEqual((score["citations_verified"], score["citations_claimed"]), (1, 2))
        prediction["answers"]["posterior"] = True
        self.assertFalse(score_case(question, prediction)["numeric"])

    def test_symbolic_scalar_and_boolean_answers(self):
        question = case("wrong", disposition="wrong", first_error_line=1, answers={
            "probability": {"value": 1 / (1 + e), "tolerance": .000001},
            "independent": {"value": False, "tolerance": 0},
        })
        prediction = {"disposition": "wrong", "first_error_line": 1,
                      "answers": {"probability": "1/(1+e)", "independent": False}}
        self.assertTrue(score_case(question, prediction)["numeric"])
        prediction["answers"]["probability"] = "1e10**99999"
        self.assertFalse(score_case(question, prediction)["numeric"])

    def test_clarification_needs_the_right_condition_and_no_definitive_error(self):
        question = case("ambiguous", disposition="clarify", clarification={"missing_conditions": ["independence"]})
        self.assertFalse(score_case(question, {"disposition": "clarify", "first_error_line": None})["clarified"])
        good = {"disposition": "clarify", "first_error_line": None, "missing_conditions": ["independence"]}
        self.assertTrue(score_case(question, good)["clarified"])
        self.assertFalse(score_case(question, good | {"first_error_line": 2})["composite"])
        self.assertFalse(score_case(question, good | {"answers": {"probability": 0.5}})["composite"])

    def test_verification_requires_order_and_checked_revision(self):
        required = {"badge": "差异待核对", "revised_badge": "模拟与理论相容",
                    "actions": ["check_event", "check_denominator", "check_sampling", "revise_analytic", "recheck_same_seed"]}
        question = case("verification", verification=required)
        prediction = {"disposition": "correct", "first_error_line": None, "verification": required}
        self.assertTrue(score_case(question, prediction)["verification"])
        self.assertFalse(score_case(question, prediction | {
            "verification": required | {"actions": list(reversed(required["actions"]))},
        })["verification"])

    def test_missing_condition_matches_natural_language_without_publishing_labels(self):
        question = case("ambiguous", disposition="clarify", clarification={"missing_conditions": ["sigma_known_or_sample_sd"]})
        prediction = {"disposition": "clarify", "first_error_line": None,
                      "missing_conditions": ["给出的是已知总体标准差还是本次样本标准差？"]}
        self.assertTrue(score_case(question, prediction)["clarified"])
        prediction["missing_conditions"] = ["样本是否相互独立？"]
        self.assertFalse(score_case(question, prediction)["clarified"])

    def test_invalid_output_on_correct_alternative_is_uncertainty_not_false_positive(self):
        question = case("alternative")
        runs = [
            {"group": group, "case_id": "alternative", "status": "ok" if group != "multi_agent" else "invalid_output",
             "prediction": {"disposition": "wrong", "first_error_line": 1} if group == "bare" else {
                 "disposition": "correct", "first_error_line": None},
             "metrics": {"model_calls": 1, "elapsed_ms": 10, "total_tokens": 20},
            }
            for group in GROUPS
        ]
        summary = summarize_runs([question], runs, "fixture", "deepseek-flash")
        self.assertEqual(summary["groups"]["bare"]["false_positive_rate"]["count"], 1)
        self.assertEqual(summary["groups"]["multi_agent"]["false_positive_rate"]["count"], 0)
        self.assertEqual(summary["groups"]["multi_agent"]["invalid_outputs"], 1)
        self.assertEqual(summary["groups"]["multi_agent"]["composite_accuracy"]["count"], 0)
        with self.assertRaises(ValueError):
            summarize_runs([question], runs[:-1], "fixture", "deepseek-flash")
