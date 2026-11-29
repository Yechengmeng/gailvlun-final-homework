import math
import unittest
from fractions import Fraction
from unittest.mock import patch

from scipy.stats import binom, hypergeom, norm, t

from backend.tools.flipper import compare_conditions


def metrics(variant):
    return {metric["key"]: metric for metric in variant["metrics"]}


class Phase5FlipperTests(unittest.TestCase):
    def test_sampling_accounts_for_finite_population_and_holds_ratio_fixed(self):
        result = compare_conditions("sampling", {"population": 12, "successes": 3, "draws": 6, "observed": 2})
        with_replacement, without_replacement = result["variants"]
        first, second = metrics(with_replacement), metrics(without_replacement)
        self.assertEqual(Fraction(first["probability"]["exact"]), Fraction(1215, 4096))
        self.assertAlmostEqual(second["probability"]["value"], hypergeom.pmf(2, 12, 3, 6))
        self.assertEqual(second["correction"]["exact"], "6/11")
        self.assertAlmostEqual(second["variance"]["value"], first["variance"]["value"] * 6 / 11)
        for series in result["charts"][0]["series"]:
            self.assertAlmostEqual(sum(y for _, y in series["points"]), 1)
        fixed, changing = [series["points"] for series in result["charts"][1]["series"]]
        self.assertEqual(changing[0], [12, second["probability"]["value"]])
        for (population, expected), (same_population, actual) in zip(fixed, changing):
            self.assertEqual(population, same_population)
            self.assertAlmostEqual(expected, binom.pmf(2, 6, 0.25))
            self.assertAlmostEqual(actual, hypergeom.pmf(2, population, population // 4, 6))
        self.assertLess(abs(changing[-1][1] - fixed[-1][1]), abs(changing[0][1] - fixed[0][1]))
        self.assertFalse(without_replacement["lab"]["params"]["replace"])

    def test_sampling_supports_full_census_and_impossible_observation(self):
        result = compare_conditions("sampling", {"population": 5, "successes": 1, "draws": 5, "observed": 3})
        without_replacement = metrics(result["variants"][1])
        self.assertEqual(without_replacement["probability"]["value"], 0)
        self.assertEqual(without_replacement["correction"]["value"], 0)
        self.assertEqual(without_replacement["variance"]["value"], 0)

    def test_alarm_compares_conditionally_independent_draws_and_full_reuse(self):
        result = compare_conditions("alarm")
        independent, reused = [metrics(variant) for variant in result["variants"]]
        self.assertEqual(independent["true_likelihood"]["exact"], "361/400")
        self.assertEqual(reused["true_likelihood"]["exact"], "19/20")
        self.assertAlmostEqual(independent["posterior"]["value"], 225625 / 226624)
        self.assertAlmostEqual(reused["posterior"]["value"], 475 / 1474)
        undefined = compare_conditions("alarm", {"sensitivity": 0, "false_positive_rate": 0})
        self.assertTrue(all(metrics(variant)["posterior"]["value"] is None for variant in undefined["variants"]))

    def test_interval_reports_two_scales_cutoffs_and_widths(self):
        result = compare_conditions("interval", {"n": 8, "confidence": 0.99, "mean": 20, "sigma": 1, "sample_sd": 1.5})
        known, unknown = [metrics(variant) for variant in result["variants"]]
        self.assertAlmostEqual(known["critical"]["value"], norm.isf(0.005))
        self.assertEqual(unknown["df"]["value"], 7)
        self.assertAlmostEqual(unknown["critical"]["value"], t.isf(0.005, 7))
        for variant, deviation in ((known, 1), (unknown, 1.5)):
            self.assertAlmostEqual(variant["width"]["value"], 2 * variant["critical"]["value"] * deviation / math.sqrt(8))
            self.assertEqual(sum(variant["interval"]["value"]), 40)

    def test_test_tails_use_observed_z_and_power_uses_alternative_mean(self):
        base = {"n": 25, "alpha": 0.05, "null_mean": 10, "sigma": 2, "observed_mean": 9.2, "alternative_mean": 9.4}
        result = compare_conditions("test", base | {"side": "left"})
        left, two = [metrics(variant) for variant in result["variants"]]
        for variant in (left, two):
            self.assertAlmostEqual(variant["z"]["value"], -2)
            self.assertAlmostEqual(variant["power"]["value"] + variant["beta"]["value"], 1)
        self.assertAlmostEqual(left["p_value"]["value"], norm.cdf(-2))
        self.assertAlmostEqual(two["p_value"]["value"], 2 * norm.cdf(-2))
        self.assertAlmostEqual(left["power"]["value"], norm.cdf(norm.ppf(0.05) + 1.5))
        self.assertAlmostEqual(two["power"]["value"], norm.cdf(norm.ppf(0.025) + 1.5) + norm.sf(norm.isf(0.025) + 1.5))
        right = metrics(compare_conditions("test", base | {"side": "right"})["variants"][0])
        self.assertAlmostEqual(right["p_value"]["value"], norm.sf(-2))
        self.assertEqual(result["variants"][0]["lab"]["params"]["alternative"], "less")

    def test_power_handoff_does_not_send_effects_outside_lab_range(self):
        result = compare_conditions("test", {"null_mean": 0, "alternative_mean": 5.01, "sigma": 1})
        self.assertTrue(all(variant["lab"] is None and variant["lab_note"] for variant in result["variants"]))
        self.assertGreater(metrics(result["variants"][0])["power"]["value"], 0.99)
        single = compare_conditions("test", {"n": 1})
        self.assertTrue(all(variant["lab"]["params"]["n"] == 1 for variant in single["variants"]))

    def test_invalid_input_raises_value_error_and_no_unverified_source_is_exported(self):
        for group, params in (
            ("bad", {}), ("sampling", {"population": 5, "draws": 6}), ("sampling", {"draws": True}),
            ("alarm", {"prior": float("nan")}), ("interval", {"n": 1}), ("test", {"side": "lower"}),
            ("test", {"alpha": 1}), ("test", {"sigma": 0}), ("test", {"two_sided": "true"}),
        ):
            with self.subTest(group=group, params=params), self.assertRaises(ValueError):
                compare_conditions(group, params)
        with patch("backend.tools.flipper.get_item", return_value={"verified": False}):
            result = compare_conditions("alarm")
        self.assertTrue(all(variant["sources"] == [] for variant in result["variants"]))


if __name__ == "__main__":
    unittest.main()
