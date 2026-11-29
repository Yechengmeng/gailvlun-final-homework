import json
import unittest


class DualVerificationTests(unittest.TestCase):
    def test_tool_rejects_work_exceeding_simulation_budget(self):
        with self.assertRaisesRegex(ValueError, "n_trials"):
            self.verify("bayes_2_3_2", n_trials=5_000_001)
        with self.assertRaisesRegex(ValueError, "模拟"):
            self.verify("sample_variance", n_trials=31_000, parameters={"n": 1000})

    def setUp(self):
        from backend.tools import dual_verify

        self.verify = dual_verify.verify_case

    def test_bayes_conditions_on_positive_results(self):
        result = self.verify("bayes_2_3_2")
        self.assertAlmostEqual(result["analytic_probability"], 475 / 1474)
        self.assertEqual(result["analytic_answer"]["exact_probability"], "475/1474")
        self.assertAlmostEqual(result["analytic_answer"]["conditioning_probability"], 0.002948)
        self.assertEqual(result["N"], 50_000)
        self.assertTrue(100 < result["n_eff"] < 200)
        self.assertEqual(result["estimate"], result["successes"] / result["n_eff"])
        self.assertGreater(result["wilson_width"], 0.04)
        self.assertEqual(result["badge"], "有效样本不足")
        self.assertGreater(result["needed_n_eff"], result["n_eff"])
        self.assertGreater(result["needed_N"], result["N"])
        self.assertEqual(result["conflict_review"], [])
        json.dumps(result, allow_nan=False)

    def test_reused_alarm_matches_single_test_simulation(self):
        single = self.verify("bayes_2_3_2", n_trials=1_000_000)
        reused = self.verify("reused_alarm", n_trials=1_000_000)
        self.assertEqual(reused["analytic_probability"], single["analytic_probability"])
        self.assertEqual(reused["n_eff"], single["n_eff"])
        self.assertEqual(reused["successes"], single["successes"])
        self.assertLessEqual(reused["wilson_width"], 0.04)
        self.assertEqual(reused["badge"], "模拟与理论相容")
        self.assertTrue(reused["limitation"])

    def test_precise_conflict_reports_review_order(self):
        result = self.verify("reused_alarm", n_trials=1_000_000, claimed_probability=0.95)
        self.assertEqual(result["badge"], "差异待核对")
        self.assertEqual(result["conflict_review"], ["事件定义", "分母", "抽样规则"])
        self.assertEqual(result["checked_probability"], 0.95)
        self.assertAlmostEqual(result["analytic_probability"], 475 / 1474)

    def test_imprecise_run_does_not_judge_claim(self):
        result = self.verify("bayes_2_3_2", claimed_probability=0.95)
        self.assertEqual(result["badge"], "有效样本不足")
        self.assertEqual(result["conflict_review"], [])

    def test_zero_positive_results_report_no_wilson_evidence(self):
        result = self.verify("bayes_2_3_2", n_trials=1)
        self.assertEqual(result["n_eff"], 0)
        self.assertEqual(result["successes"], 0)
        self.assertIsNone(result["estimate"])
        self.assertIsNone(result["wilson_95"])
        self.assertIsNone(result["wilson_width"])
        self.assertEqual(result["badge"], "有效样本不足")
        self.assertGreater(result["needed_N"], result["needed_n_eff"])

    def test_boundary_success_rate_still_needs_trials_for_precision(self):
        result = self.verify(
            "reused_alarm", n_trials=10, parameters={"prior": 1, "sensitivity": 1},
        )
        self.assertEqual(result["estimate"], 1.0)
        self.assertAlmostEqual(result["wilson_95"][0], 0.7224672, places=6)
        self.assertEqual(result["wilson_95"][1], 1.0)
        self.assertEqual(result["badge"], "有效样本不足")
        self.assertEqual(result["needed_n_eff"], 93)
        self.assertEqual(result["needed_N"], 93)

    def test_sample_variance_checks_event_and_compares_estimator_means(self):
        result = self.verify("sample_variance", parameters={"mean": 5, "sigma": 2})
        answer = result["analytic_answer"]
        simulation = result["simulation_details"]
        self.assertEqual(result["parameters"]["threshold"], 4)
        self.assertAlmostEqual(result["analytic_probability"], 0.5711201424469454)
        self.assertAlmostEqual(result["estimate"], result["analytic_probability"], delta=0.01)
        self.assertEqual(answer["expected_variance_n_minus_1"], 4.0)
        self.assertEqual(answer["expected_variance_n"], 3.5)
        self.assertAlmostEqual(simulation["mean_variance_n_minus_1"], 4.0, delta=0.03)
        self.assertAlmostEqual(simulation["mean_variance_n"], 3.5, delta=0.03)
        self.assertEqual(result["n_eff"], result["N"])
        self.assertIn("S²", result["event"])

    def test_known_sigma_recomputes_textbook_interval_and_coverage(self):
        result = self.verify("ci_7_2_1")
        answer = result["analytic_answer"]
        self.assertEqual(answer["n"], 10)
        self.assertAlmostEqual(answer["critical_value"], 1.959963984540054)
        self.assertAlmostEqual(answer["interval"][0], 1.3862498384493809)
        self.assertAlmostEqual(answer["interval"][1], 1.445750161550619)
        self.assertAlmostEqual(result["analytic_probability"], 0.95)
        self.assertAlmostEqual(result["estimate"], 0.95, delta=0.01)
        self.assertEqual(result["badge"], "模拟与理论相容")

    def test_unknown_sigma_recomputes_textbook_interval_and_t_coverage(self):
        result = self.verify("ci_7_2_2")
        answer = result["analytic_answer"]
        self.assertEqual(answer["df"], 7)
        self.assertAlmostEqual(answer["sample_mean"], 12.15)
        self.assertAlmostEqual(answer["sample_std"], 0.2)
        self.assertAlmostEqual(answer["interval"][0], 11.90254916297944)
        self.assertAlmostEqual(answer["interval"][1], 12.39745083702056)
        self.assertAlmostEqual(result["analytic_probability"], 0.99)
        self.assertAlmostEqual(result["estimate"], 0.99, delta=0.005)
        self.assertEqual(result["badge"], "模拟与理论相容")

    def test_literal_z_critical_on_unknown_sigma_reduces_coverage(self):
        result = self.verify("ci_7_2_2", parameters={"confidence": 0.95, "critical": 1.96})
        self.assertEqual(result["analytic_answer"]["nominal_confidence"], 0.95)
        self.assertAlmostEqual(result["analytic_probability"], 0.909180304631819)
        self.assertAlmostEqual(result["estimate"], 0.909, delta=0.01)

    def test_invalid_inputs_are_rejected_before_running(self):
        with self.assertRaises(ValueError):
            self.verify("bayes_2_3_2", n_trials=0)
        with self.assertRaises(ValueError):
            self.verify("bayes_2_3_2", parameters={"sensitivity": 0, "false_positive_rate": 0})
        with self.assertRaises(ValueError):
            self.verify("ci_7_2_2", parameters={"observations": [12.1]})
        with self.assertRaises(ValueError):
            self.verify("sample_variance", claimed_probability=float("nan"))
        with self.assertRaises(ValueError):
            self.verify("ci_7_2_1", parameters={"unknown": 1})
