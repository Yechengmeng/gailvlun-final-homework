import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend.tools import symbolic_audit, textbook


class TextbookTests(unittest.TestCase):
    def test_example_number_links_to_verified_original_and_conditions(self):
        result = textbook.search_textbook("请找例 2.3.2", chain=1)
        primary = result["matches"][0]
        self.assertEqual((primary["id"], primary["printed_page"], primary["pdf_page"]),
                         ("example-2.3.2", 34, 46))
        self.assertTrue(primary["conditions"])

    def test_direction_error_proposes_verified_precedents_and_short_question(self):
        result = textbook.search_textbook(error_code="conditional_direction")
        self.assertEqual(result["matches"][0]["id"], "definition-2.1.1")
        self.assertTrue(result["prerequisites"])
        self.assertGreater(len(result["ambiguities"]), 1)
        self.assertTrue(result["disambiguation_question"].endswith("？"))
        for row in result["matches"] + result["prerequisites"] + result["ambiguities"]:
            self.assertIs(row["verified"], True)

    def test_unverified_items_and_toc_never_appear_as_matches_or_prerequisites(self):
        publish = {"id": "visible", "title": "课堂案例", "verified": True,
                   "prerequisite_ids": ["to-review", "fake-true", "toc-pending", "toc-ok"]}
        items = {"items": [publish, {"id": "to-review", "title": "课堂案例", "verified": False},
                            {"id": "fake-true", "title": "课堂案例", "verified": 1}]}
        toc = {"chapters": [{"id": "toc-pending", "title": "课堂案例"},
                            {"id": "toc-ok", "title": "概率公理", "verified": True}],
               "back_matter": []}
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "items.json").write_text(json.dumps(items), encoding="utf-8")
            (path / "toc.json").write_text(json.dumps(toc), encoding="utf-8")
            with patch.object(textbook, "TEXTBOOK_DATA", path):
                result = textbook.search_textbook("课堂案例")
                self.assertEqual([row["id"] for row in result["matches"]], ["visible"])
                self.assertEqual(result["matches"][0]["prerequisite_ids"], ["toc-ok"])
                self.assertEqual([row["id"] for row in result["prerequisites"]], ["toc-ok"])
                self.assertIsNone(textbook.get_item("toc-pending"))
                self.assertIsNone(textbook.get_item("fake-true"))

    def test_chain_filter_and_limit(self):
        result = textbook.search_textbook("方差", chain=2, limit=1)
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(result["matches"][0]["chain"], 2)
        self.assertEqual(textbook.search_textbook("无关短语不存在")['matches'], [])


class AuditTests(unittest.TestCase):
    def test_algebra_detects_first_red_at_original_line_number(self):
        steps = [{"line": 2, "left": "(x + 1)^2", "right": "x^2 + 2*x + 1"},
                 {"line": 4, "expr": "x^2 + 2*x + 2"}, "5 = 4"]
        result = symbolic_audit.audit_steps(steps)
        self.assertEqual(result["first_error_line"], 4)
        self.assertEqual([row["status"] for row in result["steps"]], ["green", "red", "red"])
        self.assertTrue(result["steps"][1]["counterexample"])

    def test_plain_and_latex_rationals_are_exact(self):
        result = symbolic_audit.audit_steps([r"$\frac{1}{3} + \frac{1}{6} = 0.5$",
                                            r"$\sqrt{4} = 2$", "1.96 = 2"])
        self.assertEqual([row["status"] for row in result["steps"]], ["green", "green", "red"])

    def test_unicode_superscripts_keep_exponent_meaning(self):
        result = symbolic_audit.audit_steps(["x² = x*x", "5⁻² = 1/25"])
        self.assertEqual([row["status"] for row in result["steps"]], ["green", "green"])

    def test_cancellation_with_an_unstated_denominator_is_not_green(self):
        result = symbolic_audit.audit_steps(["x/x=1", "1/x=2/x", "1/0=0"])
        self.assertEqual([row["status"] for row in result["steps"]], ["yellow", "red", "unverified"])
        self.assertNotEqual(result["steps"][1]["counterexample"]["values"]["x"], "0")

    def test_positive_domain_supports_cancellation_and_square_root_identity(self):
        result = symbolic_audit.audit_steps(["x/x=1", "sqrt(x^2)=x"], {"domains": {"x": "positive"}})
        self.assertEqual([row["status"] for row in result["steps"]], ["green", "green"])

    def test_arbitrary_python_is_never_evaluated(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "audit-must-not-write"
            expression = f"__import__('pathlib').Path({str(target)!r}).touch() = 0"
            result = symbolic_audit.audit_steps([expression])
            self.assertEqual(result["steps"][0]["status"], "unverified")
            self.assertFalse(target.exists())

    def test_missing_probability_assumptions_are_yellow(self):
        result = symbolic_audit.audit_steps(["E(XY)=E(X)E(Y)", "D(X+Y)=D(X)+D(Y)",
                                            "P(AB)=P(A)P(B)", r"P(A\mid B)=P(B\mid A)"])
        self.assertEqual([row["error_code"] for row in result["steps"]], [
            "expectation_factorization", "variance_additivity", "event_independence", "conditional_direction"])
        self.assertEqual([row["status"] for row in result["steps"]], ["yellow"] * 4)
        self.assertIsNone(result["first_error_line"])

    def test_uncorrelated_does_not_prove_event_independence(self):
        result = symbolic_audit.audit_steps(["E(X*Y)=E(X)*E(Y)", "P(A∩B)=P(A)*P(B)"],
                                            {"uncorrelated": True})
        self.assertEqual([row["status"] for row in result["steps"]], ["green", "yellow"])

    def test_product_variance_is_not_read_as_additivity(self):
        result = symbolic_audit.audit_steps(["D(XY)=D(X)+D(Y)"], {"uncorrelated": True})
        self.assertEqual(result["steps"][0]["status"], "unverified")

    def test_independence_does_not_remove_a_zero_probability_condition(self):
        step = "P(A|B)=P(A)"
        for values, expected in [({}, "yellow"), ({"B": 0}, "red"), ({"B": "1/2"}, "green")]:
            with self.subTest(values=values):
                result = symbolic_audit.audit_steps([step], {"independent": True, "event_probabilities": values})
                self.assertEqual(result["steps"][0]["status"], expected)

    def test_step_claim_does_not_establish_independence(self):
        step = {"line": 5, "left": "P(A∩B)", "right": "P(A)*P(B)",
                "rule": "event_independence", "assumptions": {"independent": True}}
        self.assertEqual(symbolic_audit.audit_steps([step])["steps"][0]["status"], "yellow")
        result = symbolic_audit.audit_steps([step], {"facts": {"independent": False}})
        self.assertEqual(result["first_error_line"], 5)

    def test_direction_swap_is_red_with_exact_unequal_conditionals(self):
        result = symbolic_audit.audit_steps(["P(A|B)=P(B|A)"], {"conditional_probabilities": {
            "P(A|B)": "1/3", "P(B|A)": "1/2"}})
        self.assertEqual(result["first_error_line"], 1)
        self.assertEqual(result["steps"][0]["status"], "red")

    def test_direction_swap_accepts_plus_as_detection_event(self):
        self.assertEqual(symbolic_audit.audit_steps(["P(A|+)=P(+|A)"],
            {"conditional_equal": False})["first_error_line"], 1)

    def test_small_sample_statistics_assumptions_and_degrees(self):
        result = symbolic_audit.audit_steps([{"rule": "unknown_variance_z"},
            {"rule": "sample_variance_n"}, {"rule": "wrong_degrees_of_freedom", "used_df": "n"}],
            {"variance_known": False, "population_normal": True, "sample_size": 8, "unbiased": True})
        self.assertEqual([row["status"] for row in result["steps"]], ["red", "red", "red"])
        self.assertEqual(result["first_error_line"], 1)

    def test_small_sample_statistics_from_plain_and_latex_steps(self):
        result = symbolic_audit.audit_steps(["用 z 临界值构造均值置信区间",
            r"S²=\frac{1}{n}\sum_i(X_i-\bar{X})^2", "t 分布的自由度=n"],
            {"variance_known": False, "population_normal": True, "sample_size": 8, "unbiased": True})
        self.assertEqual([row["error_code"] for row in result["steps"]],
            ["unknown_variance_z", "sample_variance_n", "wrong_degrees_of_freedom"])
        self.assertEqual([row["status"] for row in result["steps"]], ["red", "red", "red"])

    def test_mle_denominator_is_valid_when_task_allows_it(self):
        step = {"rule": "sample_variance_n"}
        self.assertEqual(symbolic_audit.audit_steps([step])["steps"][0]["status"], "yellow")
        result = symbolic_audit.audit_steps([step], {"variance_target": "normal_mle",
            "population_normal": True, "sample_size": 8})
        self.assertEqual(result["steps"][0]["status"], "green")

    def test_numeric_agreement_does_not_make_an_unresolved_identity_green(self):
        result = symbolic_audit.audit_steps(["sin(x)=0"], {"bindings": {"x": "pi"}})
        self.assertEqual(result["steps"][0]["status"], "unverified")
        self.assertEqual(result["steps"][0]["fallback"]["agreement_points"], 1)


if __name__ == "__main__":
    unittest.main()
