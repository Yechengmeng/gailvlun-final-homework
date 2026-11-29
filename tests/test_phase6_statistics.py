import unittest

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy import stats

from backend.stats_api import router


BASE = {
    "goal": "test", "parameter": "mean", "design": "one", "normality": "yes",
    "sigma_known": "no", "equal_variance": "unknown", "alternative": "two-sided",
    "alpha": 0.05,
}
ONE = [2, 4, 5, 6, 8, 10, 11, 13]
SECOND = [1, 3, 5, 6, 9, 9, 12, 17]


class Phase6StatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = FastAPI()
        app.include_router(router)
        cls.client = TestClient(app)

    def compass(self, **changes):
        response = self.client.post("/api/tools/compass", json=BASE | changes)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def analyze(self, second=None, **changes):
        values = map(str, ONE) if second is None else (f"{a},{b}" for a, b in zip(ONE, second))
        data = {"csv": "\n".join(values), "header": False} | changes
        response = self.client.post("/api/tools/csv-check", json=BASE | data)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_decisions_distinguish_missing_conditions_and_teaching_scope(self):
        for goal in ("test", "estimate"):
            for design, sigma, equal, parameter, expected in (
                ("one", "yes", "unknown", "mean", "one_z"),
                ("one", "no", "unknown", "mean", "one_t"),
                ("independent", "yes", "unknown", "mean", "two_z"),
                ("independent", "no", "yes", "mean", "pooled_t"),
                ("independent", "no", "unknown", "mean", "welch_t"),
                ("independent", "no", "no", "mean", "welch_t"),
                ("paired", "no", "unknown", "mean", "paired_t"),
                ("paired", "yes", "unknown", "mean", "paired_z"),
                ("one", "unknown", "unknown", "variance", "chi_square"),
                ("independent", "unknown", "unknown", "variance", "variance_f"),
            ):
                with self.subTest(goal=goal, method=expected):
                    result = self.compass(goal=goal, design=design, sigma_known=sigma,
                                          equal_variance=equal, parameter=parameter)
                    self.assertEqual(result["status"], "ready")
                    self.assertEqual(result["method"]["id"], expected)
                    self.assertEqual(len(result["steps"]), 5)
                    self.assertTrue(result["method"]["formula"])
                    self.assertTrue(result["references"])
                    for reference in result["references"]:
                        self.assertTrue(reference["verified"])
                        self.assertEqual(reference["pdf_page"], reference["printed_page"] + 12)
                    if expected in {"paired_z", "two_z"} or (expected in {"paired_t", "welch_t"} and goal == "estimate"):
                        self.assertTrue(all(ref["relation"] == "foundation" for ref in result["references"]))
                    if expected == "paired_t" and goal == "test":
                        self.assertEqual(result["references"][0]["relation"], "direct")
                        self.assertEqual(result["references"][0]["pdf_page"], 220)
                    if expected == "welch_t" and goal == "test":
                        self.assertEqual(result["references"][0]["relation"], "direct")
                        self.assertEqual(result["references"][0]["pdf_page"], 230)
        self.assertEqual(self.compass(normality="unknown")["status"], "missing")
        self.assertEqual(self.compass(sigma_known="unknown")["status"], "missing")
        self.assertEqual(self.compass(design="unknown")["status"], "missing")
        self.assertEqual(self.compass(normality="no")["status"], "unsupported")
        self.assertEqual(self.compass(design="paired", parameter="variance")["status"], "unsupported")

    def test_ci_and_tails_match_scipy(self):
        for alternative in ("two-sided", "less", "greater"):
            result = self.analyze(alternative=alternative, null_value=6)
            inference = result["inference"]
            exact = stats.ttest_1samp(ONE, popmean=6, alternative=alternative)
            self.assertAlmostEqual(inference["statistic"], exact.statistic)
            self.assertAlmostEqual(inference["p_value"], exact.pvalue)
            self.assertEqual(inference["df"], exact.df)
            bounds = exact.confidence_interval()
            for actual, expected in zip(inference["confidence_interval"], bounds):
                if np.isfinite(expected):
                    self.assertAlmostEqual(actual, expected)
                else:
                    self.assertIsNone(actual)
            self.assertEqual(len(inference["steps"]), 5)
            self.assertEqual(len(result["density"]["critical_tails"]), 2 if alternative == "two-sided" else 1)
            self.assertEqual(len(result["density"]["p_value_tails"]), 2 if alternative == "two-sided" else 1)
            self.assertEqual(sum(b["count"] for b in result["summaries"][0]["histogram"]), len(ONE))

    def test_two_group_and_paired_inference_matches_scipy(self):
        for equal in (True, False):
            result = self.analyze(SECOND, design="independent", equal_variance="yes" if equal else "no")
            exact = stats.ttest_ind(ONE, SECOND, equal_var=equal)
            for key, expected in (("statistic", exact.statistic), ("p_value", exact.pvalue), ("df", exact.df)):
                self.assertAlmostEqual(result["inference"][key], expected)
            levene = next(test for test in result["diagnostics"] if test["name"] == "levene")
            self.assertAlmostEqual(levene["p_value"], stats.levene(ONE, SECOND).pvalue)
        after = [4, 4, 2, 7, 7, 6, 9, 16]
        paired = self.analyze(after, design="paired")
        self.assertAlmostEqual(paired["inference"]["p_value"], stats.ttest_rel(ONE, after).pvalue)
        self.assertEqual([check["name"] for check in paired["diagnostics"]], ["shapiro"])
        self.assertAlmostEqual(paired["diagnostics"][0]["p_value"], stats.shapiro(np.subtract(ONE, after)).pvalue)
        self.assertEqual(len(paired["summaries"]), 3)
        contradicted = self.analyze(SECOND, design="paired")
        self.assertIsNone(contradicted["inference"])
        self.assertLess(contradicted["diagnostics"][0]["p_value"], 0.05)

    def test_asymmetric_sampling_distributions_use_equal_tail_convention(self):
        result = self.analyze(parameter="variance", null_value=10)
        inference = result["inference"]
        sample_var = np.var(ONE, ddof=1)
        df = len(ONE) - 1
        exact = stats.chi2(df)
        x = df * sample_var / 10
        self.assertAlmostEqual(inference["statistic"], x)
        self.assertAlmostEqual(inference["p_value"], 2 * min(exact.cdf(x), exact.sf(x)))
        self.assertAlmostEqual(inference["confidence_interval"][0], df * sample_var / exact.isf(0.025))
        self.assertAlmostEqual(inference["confidence_interval"][1], df * sample_var / exact.ppf(0.025))
        self.assertEqual(result["density"]["critical"], [exact.ppf(0.025), exact.isf(0.025)])
        tail_l, tail_r = result["density"]["p_value_tails"]
        self.assertAlmostEqual(exact.cdf(tail_l["x"][-1]), exact.sf(tail_r["x"][0]))

        result = self.analyze(SECOND, design="independent", parameter="variance", alternative="greater")
        exact = stats.f(df, df)
        ratio = sample_var / np.var(SECOND, ddof=1)
        self.assertEqual(result["inference"]["df"], [df, df])
        self.assertAlmostEqual(result["inference"]["estimate"], ratio)
        self.assertAlmostEqual(result["inference"]["p_value"], exact.sf(ratio))
        self.assertAlmostEqual(result["inference"]["confidence_interval"][0], ratio / exact.isf(0.05))
        self.assertIsNone(result["inference"]["confidence_interval"][1])

    def test_known_sigma_and_point_estimates(self):
        two = self.analyze(SECOND, design="independent", sigma_known="yes", sigma1=3, sigma2=5)
        z = (np.mean(ONE) - np.mean(SECOND)) / np.sqrt((3**2 + 5**2) / len(ONE))
        self.assertAlmostEqual(two["inference"]["statistic"], z)
        self.assertAlmostEqual(two["inference"]["p_value"], 2 * stats.norm.sf(abs(z)))
        one = self.analyze(goal="estimate", sigma_known="yes", sigma1=3)
        self.assertIsNone(one["inference"]["p_value"])
        self.assertIn("estimate", one["inference"])
        self.assertIsNone(one["density"])
        missing = self.analyze(sigma_known="yes")
        self.assertIsNone(missing["inference"])
        self.assertTrue(missing["warnings"])

    def test_non_normality_and_missing_pairing_do_not_claim_premises(self):
        skewed = "0\n0\n0\n0\n0\n0\n1\n100"
        result = self.analyze(csv=skewed)
        self.assertIsNone(result["inference"])
        self.assertLess(result["diagnostics"][0]["p_value"], 0.05)
        self.assertTrue(any("符号" in item["name"] for item in result["alternatives"]))
        self.assertIsNone(self.analyze(SECOND, design="unknown")["inference"])
        no_premise = self.analyze(normality="unknown")
        self.assertEqual(no_premise["compass"]["status"], "missing")
        self.assertIn("证明", no_premise["diagnostics"][0]["interpretation"])

    def test_bad_csv_and_unusable_samples_are_reported(self):
        for csv in ("", "x\n1", "1\nNaN", "1,2\n3", "1,2,3", "1\nInfinity",
                    '1\n"3', "1\n1e999", "1\n1e308\n-1e308", "1\n" * 5001, "0" * 1_000_001):
            with self.subTest(csv=csv[:30]):
                response = self.client.post("/api/tools/csv-check", json=BASE | {"csv": csv, "header": False})
                self.assertEqual(response.status_code, 422, response.text[:200])
        constant = self.analyze(csv="x\n2\n2\n2", header=True)
        self.assertIsNone(constant["inference"])
        self.assertIsNone(constant["diagnostics"][0]["p_value"])
        two = self.analyze(csv="1\n2")
        self.assertIsNone(two["diagnostics"][0]["p_value"])

    def test_variance_incompatibility_withholds_pooled_inference(self):
        group1 = [-3, -2, -1, 0, 0, 1, 2, 3]
        group2 = [7 * x for x in group1]
        csv = "\n".join(f"{x},{y}" for x, y in zip(group1, group2))
        pooled = self.analyze(group2, csv=csv, design="independent", equal_variance="yes")
        self.assertLess(pooled["diagnostics"][-1]["p_value"], 0.05)
        self.assertIsNone(pooled["inference"])
        welch = self.analyze(group2, csv=csv, design="independent")
        self.assertEqual(welch["compass"]["method"]["id"], "welch_t")
        self.assertAlmostEqual(welch["inference"]["df"], stats.ttest_ind(group1, group2, equal_var=False).df)

    def test_independent_csv_supports_only_trailing_empty_cells(self):
        group1 = [-3, -2, -1, 0, 1, 2, 3]
        group2 = [-4, -2, 0, 2, 4]
        csv = "\n".join(f"{x},{group2[i] if i < len(group2) else ''}" for i, x in enumerate(group1))
        result = self.analyze(csv=csv, design="independent")
        self.assertEqual([sample["n"] for sample in result["summaries"]], [7, 5])
        exact = stats.ttest_ind(group1, group2, equal_var=False)
        self.assertAlmostEqual(result["inference"]["statistic"], exact.statistic)
        self.assertAlmostEqual(result["inference"]["p_value"], exact.pvalue)
        self.assertAlmostEqual(result["inference"]["df"], exact.df)
        result = self.analyze(csv="x,y\n1,2\n3,4\n,6", header=True, design="independent")
        self.assertEqual([sample["n"] for sample in result["summaries"]], [2, 3])
        payload = BASE | {"header": False}
        invalid = [("independent", "1,\n2,3"), ("independent", "1,\n2,"), ("independent", "1,2\n,\n3,"),
                   ("independent", "1,2\n3"), ("paired", "1,2\n3,"), ("unknown", "1,2\n3,")]
        for design, values in invalid:
            response = self.client.post("/api/tools/csv-check", json=payload | {"csv": values, "design": design})
            self.assertEqual(response.status_code, 422, response.text[:200])

    def test_robust_comparisons_use_separate_hypotheses(self):
        independent = self.analyze(SECOND, design="independent", normality="no", null_value=2, alternative="less")
        self.assertIsNone(independent["inference"])
        rank = independent["alternatives"][0]
        self.assertAlmostEqual(rank["p_value"], stats.mannwhitneyu(np.subtract(ONE, 2), SECOND, alternative="less").pvalue)
        self.assertIn("分布", rank["hypothesis"])
        dispersion = self.analyze(SECOND, design="independent", normality="no", parameter="variance")
        self.assertAlmostEqual(dispersion["alternatives"][0]["p_value"], stats.fligner(ONE, SECOND).pvalue)
        self.assertIsNone(dispersion["inference"])

    def test_csv_unicode_limits_and_strict_numeric_parameters(self):
        valid = self.analyze(csv='\ufeff"重量"\r\n"1.1"\r\n"2.3"\r\n"3.5"', header=True)
        self.assertEqual(valid["summaries"][0]["label"], "重量")
        self.assertEqual(valid["summaries"][0]["n"], 3)
        for change in ({"csv": "重" * 333_334}, {"csv": "1,2\n3,4"}, {"alpha": True}, {"sigma1": "3"},
                       {"parameter": "variance", "null_value": 0}, {"header": "false"}):
            response = self.client.post("/api/tools/csv-check", json=(BASE | {"csv": "1\n2", "header": False} | change))
            self.assertEqual(response.status_code, 422, response.text[:200])


if __name__ == "__main__":
    unittest.main()
