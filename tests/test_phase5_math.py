import json
import unittest

from backend.tools import dual_verify, labs, symbolic_audit


class Phase5AuditTests(unittest.TestCase):
    def test_binomial_claim_checks_replacement_premise(self):
        lines = ["记录抽中的红球数。", "取到的红球数 X 服从二项分布"]
        for facts, status, first in [({}, "yellow", None), ({"replace": False}, "red", 2),
                                     ({"replace": True}, "green", None),
                                     ({"replace": False, "n": 1}, "green", None)]:
            with self.subTest(facts=facts):
                result = symbolic_audit.audit_steps(lines, facts)
                self.assertEqual(result["steps"][1]["status"], status)
                self.assertEqual(result["first_error_line"], first)
        result = symbolic_audit.audit_steps(["若有放回，X 服从二项分布。"], {"replace": False})
        self.assertIsNone(result["first_error_line"])

    def test_missing_jacobian_absolute_needs_known_inverse_derivative_sign(self):
        step = r"f_Y(y)=f_X(x(y))\frac{dx}{dy}"
        for sign, status in [(None, "yellow"), ("negative", "red"), ("positive", "green")]:
            with self.subTest(sign=sign):
                row = symbolic_audit.audit_steps([step], {"inverse_derivative_sign": sign})["steps"][0]
                self.assertEqual(row["status"], status)

    def test_omitted_jacobian_is_checked_against_the_unit_factor_exception(self):
        step = "f_Y(y)=f_X(g(y))"
        for facts, status in [({}, "yellow"), ({"inverse_abs_derivative": 2}, "red"),
                              ({"inverse_abs_derivative": 1}, "green"), ({"transform": "square"}, "red")]:
            with self.subTest(facts=facts):
                self.assertEqual(symbolic_audit.audit_steps([step], facts)["steps"][0]["status"], status)

    def test_critical_cutoff_does_not_validate_an_incorrect_rejection_region(self):
        for direction, line in (
            ("two-sided", "双侧拒绝域：Z > z_{0.025}"),
            ("less", "左侧拒绝域：Z > z_{0.05}"),
        ):
            result = symbolic_audit.audit_steps([line], {"alternative": direction, "alpha": .05})
            self.assertEqual(result["steps"][0]["status"], "red")

    def test_verification_badge_and_wilson_width_refer_to_the_same_check(self):
        result = dual_verify.verify_case("normal_mean_test", n_trials=100, parameters={"effect": 3, "alpha": .2})
        self.assertEqual(result["summary_check"], "alpha")
        self.assertEqual(result["badge"], "有效样本不足")
        self.assertGreater(result["wilson_width"], result["width_limit"])
        self.assertEqual(result["wilson_width"], result["checks"]["alpha"]["wilson_width"])

    def test_square_cdf_omitted_branch_checks_original_support(self):
        step = "F_Y(y)=P(X≤sqrt(y))"
        for support, status in [(None, "yellow"), ("both", "red"), ("nonnegative", "green")]:
            with self.subTest(support=support):
                facts = {"transform": "square", "support": support}
                row = symbolic_audit.audit_steps([step], facts)["steps"][0]
                self.assertEqual(row["status"], status)

    def test_density_may_retain_an_out_of_support_zero_density_branch(self):
        step = {"rule": "transform_branches", "used_branches": 2}
        facts = {"transform": "square", "support": "nonnegative"}
        self.assertEqual(symbolic_audit.audit_steps([step], facts)["steps"][0]["status"], "green")

    def test_extrema_combinations_follow_both_statistic_and_tail(self):
        steps = [{"rule": "extrema_event", "statistic": which, "tail": tail, "combination": "intersection"}
                 for which, tail in [("max", "cdf"), ("min", "cdf"), ("min", "survival"), ("max", "survival")]]
        rows = symbolic_audit.audit_steps(steps)["steps"]
        self.assertEqual([row["status"] for row in rows], ["green", "red", "green", "red"])
        auto = symbolic_audit.audit_steps(["P(max(X1,X2)≤x)=P(X1≤x 或 X2≤x)"])
        self.assertEqual(auto["steps"][0]["error_code"], "extrema_event")
        self.assertEqual(auto["first_error_line"], 1)

    def test_two_sided_critical_compares_each_tail_with_half_alpha(self):
        step = r"双侧拒绝域：|Z| > z_{0.05}"
        result = symbolic_audit.audit_steps([step], {"alternative": "two-sided", "alpha": 0.05})
        self.assertEqual(result["steps"][0]["error_code"], "test_critical_tail")
        self.assertEqual(result["first_error_line"], 1)
        self.assertEqual(symbolic_audit.audit_steps([step])["steps"][0]["status"], "yellow")
        row = symbolic_audit.audit_steps([r"|Z| > z_{\alpha/2}"], {"alternative": "two-sided"})["steps"][0]
        self.assertEqual(row["status"], "green")
        left = symbolic_audit.audit_steps([r"左侧拒绝域：T < -t_{\alpha/2}(24)"], {"alternative": "less"})
        self.assertEqual(left["first_error_line"], 1)

    def test_test_error_and_pvalue_definitions_use_null_and_decision(self):
        steps = ["第一类错误是 H0 为假时未拒绝 H0", "第二类错误是 H0 为假时未拒绝 H0",
                 "p值=P(H0|数据)",
                 {"rule": "p_value_definition", "condition": "null_true", "event": "as_extreme"},
                 {"rule": "p_value_definition", "condition": "null_true"}]
        result = symbolic_audit.audit_steps(steps)
        self.assertEqual([row["status"] for row in result["steps"]], ["red", "green", "red", "green", "yellow"])

    def test_symbolic_hypothesis_tests_detect_wrong_condition_and_pvalue_tail(self):
        steps = ["α=P(未拒绝H0|H0为假)", "p=P(Z≥z_obs|H1)", "p=P(Z=z_obs|H0)",
                 "p=P(Z≥z_obs|H0)", "p=P(Z≤z_obs|H0)"]
        result = symbolic_audit.audit_steps(steps, {"alternative": "greater"})
        self.assertEqual([row["status"] for row in result["steps"]], ["red", "red", "red", "green", "red"])
        self.assertEqual(symbolic_audit.audit_steps([steps[3]])["steps"][0]["status"], "yellow")


class Phase5VerificationTests(unittest.TestCase):
    def test_sampling_uses_hypergeometric_without_replacement(self):
        result = dual_verify.verify_case("sampling_distribution")
        self.assertEqual(result["analytic_answer"]["exact_probability"], "3/10")
        self.assertEqual(result["badge"], "模拟与理论相容")
        replaced = dual_verify.verify_case("sampling_distribution", parameters={"replace": True})
        self.assertEqual(replaced["analytic_answer"]["exact_probability"], "36/125")
        self.assertEqual(replaced["badge"], "模拟与理论相容")

    def test_square_cdf_checks_both_preimages(self):
        result = dual_verify.verify_case("square_transform", parameters={"threshold": 1})
        self.assertAlmostEqual(result["analytic_probability"], 0.6826894921)
        self.assertEqual(result["badge"], "模拟与理论相容")
        claimed = dual_verify.verify_case("square_transform", claimed_probability=0.8413447461)
        self.assertEqual(claimed["badge"], "差异待核对")

    def test_max_and_min_exponential_survival_are_different_events(self):
        for statistic, probability in [("min", 0.1353352832366127), ("max", 0.600423599106272)]:
            with self.subTest(statistic=statistic):
                result = dual_verify.verify_case("exponential_extrema", parameters={"statistic": statistic, "n": 2})
                self.assertAlmostEqual(result["analytic_probability"], probability)
                self.assertAlmostEqual(result["estimate"], probability, delta=0.006)

    def test_normal_mean_test_reports_independent_wilson_checks_under_h0_and_h1(self):
        result = dual_verify.verify_case("normal_mean_test")
        self.assertAlmostEqual(result["analytic_answer"]["power"], 0.51600527397)
        for key in ("alpha", "power"):
            with self.subTest(event=key):
                row = result["checks"][key]
                self.assertEqual(row["badge"], "模拟与理论相容")
                self.assertEqual(row["n_eff"], result["N"])
                self.assertLessEqual(row["wilson_width"], 0.04)
        self.assertAlmostEqual(result["checks"]["alpha"]["analytic_probability"], 0.05)
        self.assertEqual(result["successes"], result["checks"]["power"]["successes"])
        self.assertAlmostEqual(result["analytic_answer"]["counterfactual"]["alpha"], 0.1)
        json.dumps(result, allow_nan=False)

    def test_wrong_critical_verifies_the_inflated_size(self):
        result = dual_verify.verify_case("normal_mean_test", parameters={"critical": "wrong_tail"})
        self.assertAlmostEqual(result["checks"]["alpha"]["analytic_probability"], 0.1)
        self.assertEqual(result["checks"]["alpha"]["badge"], "模拟与理论相容")
        self.assertEqual(result["checks"]["power"]["badge"], "模拟与理论相容")

    def test_normal_mean_checks_do_not_advertise_compatibility_with_too_few_trials(self):
        result = dual_verify.verify_case("normal_mean_test", n_trials=10)
        self.assertEqual(result["badge"], "有效样本不足")
        self.assertEqual(result["checks"]["alpha"]["badge"], "有效样本不足")
        self.assertEqual(result["checks"]["power"]["badge"], "有效样本不足")

    def test_unknown_variance_checks_t_size_and_noncentral_t_power(self):
        result = dual_verify.verify_case("normal_mean_test", parameters={"sigma_known": False})
        answer = result["analytic_answer"]
        self.assertEqual(answer["distribution"], "t")
        self.assertEqual(answer["df"], 24)
        self.assertAlmostEqual(answer["critical"]["upper"], 2.0638985616280205)
        # Independent quadrature over the residual chi-square scale gives this power.
        self.assertAlmostEqual(answer["power"], 0.4840182806955759)
        self.assertAlmostEqual(result["checks"]["alpha"]["estimate"], 0.05, delta=0.004)
        self.assertAlmostEqual(result["checks"]["power"]["estimate"], answer["power"], delta=0.007)

    def test_new_cases_reject_out_of_domain_parameters(self):
        cases = [("sampling_distribution", {"K": 11}), ("sampling_distribution", {"n": 11}),
                 ("square_transform", {"threshold": float("inf")}), ("exponential_extrema", {"rate": 0}),
                 ("normal_mean_test", {"sigma_known": False, "n": 1}), ("normal_mean_test", {"alpha": 1})]
        for case, parameters in cases:
            with self.subTest(case=case, parameters=parameters), self.assertRaises(ValueError):
                dual_verify.verify_case(case, parameters=parameters)


class Phase5PowerLabTests(unittest.TestCase):
    def test_power_lab_exposes_densities_correct_areas_and_counterfactual(self):
        result = labs.power_lab(25, 0.05, 0.4, "two-sided", True)
        self.assertAlmostEqual(result["metrics"]["alpha"], 0.05)
        self.assertAlmostEqual(result["metrics"]["beta"] + result["metrics"]["power"], 1)
        self.assertAlmostEqual(result["counterfactual"]["alpha"], 0.1)
        self.assertEqual(len(result["areas"]["alpha"]), 2)
        self.assertEqual(len(result["areas"]["beta"]), 1)
        self.assertEqual(len(result["areas"]["power"]), 2)
        self.assertTrue(all({"z", "h0", "h1"} <= row.keys() for row in result["density"]))
        current = next(row for row in result["curve"] if row["effect"] == 0.4)
        self.assertAlmostEqual(current["power"], result["metrics"]["power"])
        self.assertAlmostEqual(current["counterfactual_power"], result["counterfactual"]["power"])
        json.dumps(result, allow_nan=False)

    def test_one_sided_power_respects_effect_direction(self):
        opposing = labs.power_lab(25, 0.05, 0.4, "less", False)
        agreeing = labs.power_lab(25, 0.05, -0.4, "less", False)
        self.assertIsNone(opposing["counterfactual"])
        self.assertIsNone(opposing["metrics"]["critical"]["upper"])
        self.assertLess(opposing["metrics"]["power"], 0.05)
        self.assertGreater(agreeing["metrics"]["power"], 0.5)
