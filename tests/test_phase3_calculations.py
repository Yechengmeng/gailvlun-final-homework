import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.storage import Store


class Phase3CalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        path = Path(temp.name) / "phase3.db"
        with patch.dict(os.environ, {"HIT_DB_PATH": str(path)}), patch("backend.llm.load_config", return_value=None):
            from backend.main import create_app
            cls.client = TestClient(create_app(db_path=path))
        cls.addClassCleanup(cls.client.close)
        cls.store = Store(path)

    def post(self, path, payload):
        response = self.client.post(f"/api/{path}", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_upper_quantiles_and_asymmetric_equal_tails(self):
        request = {"operation": "critical", "side": "upper", "value": 0.05}
        cases = (
            ({"distribution": "z"}, [1.6448536269514729]),
            ({"distribution": "t", "df": 7}, [1.8945786050900066]),
            ({"distribution": "chi2", "df": 7, "side": "two"}, [1.689869180677355, 16.012764274629323]),
            ({"distribution": "f", "df1": 3, "df2": 10}, [3.7082648190468435]),
        )
        for params, expected in cases:
            with self.subTest(params=params):
                result = self.post("tools/quantile", request | params)
                self.assertIsNone(result["probabilities"])
                self.assertEqual(len(result["critical_values"]), len(expected))
                for actual, reference in zip(result["critical_values"], expected):
                    self.assertAlmostEqual(actual, reference, places=10)

    def test_cdf_reports_selected_tail_and_keeps_small_upper_probability(self):
        request = {"distribution": "z", "operation": "cdf", "value": 9}
        upper = self.post("tools/quantile", request | {"side": "upper"})
        lower = self.post("tools/quantile", request | {"side": "lower"})
        two = self.post("tools/quantile", request | {"side": "two"})
        self.assertIsNone(upper["critical_values"])
        self.assertEqual(lower["probability"], 1)
        self.assertGreater(upper["probability"], 0)
        self.assertEqual(two["probability"], 2 * upper["probability"])
        self.assertEqual(two["probabilities"]["two"], two["probability"])
        critical = self.post("tools/quantile", request | {"operation": "critical", "side": "lower", "value": 0.05})
        self.assertAlmostEqual(critical["critical_values"][0], -1.6448536269514729)

    def test_quantile_rejects_missing_degrees_and_boundary_alpha(self):
        base = {"distribution": "f", "operation": "critical", "side": "upper", "value": 0.05}
        for payload in (base | {"df1": 5}, base | {"df1": 0, "df2": 10},
                        base | {"distribution": "z", "value": 1}):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/api/tools/quantile", json=payload).status_code, 422)

    def test_f_upper_critical_value_resolves_small_tail_areas(self):
        request = {"distribution": "f", "operation": "critical", "side": "upper", "df1": 5, "df2": 10}
        result = self.post("tools/quantile", request | {"value": 1e-17})
        self.assertAlmostEqual(result["critical_values"][0], 8217.902177126396, places=8)

    def test_bayes_reuse_and_simulation_use_different_denominators(self):
        request = {"prior": 0.001, "sensitivity": 0.95, "false_positive_rate": 0.002,
                   "n_trials": 50_000, "seed": 20_261_128, "compare": True}
        result = self.post("labs/bayes", request)
        self.assertEqual(result["natural_frequencies"], {
            "total": 10_000, "true_positive": 10, "false_positive": 20, "true_negative": 9970, "false_negative": 0,
        })
        self.assertAlmostEqual(result["posterior"], 475 / 1474)
        self.assertAlmostEqual(result["counterfactual_posterior"], 225625 / 226624)
        verification = result["verification"]
        self.assertEqual((verification["N"], verification["n_eff"], verification["badge"]),
                         (50_000, 141, "有效样本不足"))
        self.assertEqual(result["curve"]["correct"][0], 0)
        self.assertEqual(result["curve"]["correct"][-1], 1)
        self.assertIn(request["prior"], result["curve"]["prior"])
        current_prior = result["curve"]["prior"].index(request["prior"])
        self.assertEqual(result["curve"]["correct"][current_prior], result["posterior"])
        self.assertEqual(result["curve"]["incorrect"][current_prior], result["counterfactual_posterior"])

    def test_bayes_exposes_undefined_curve_end_and_no_simulated_positives(self):
        request = {"prior": 0.01, "sensitivity": 1, "false_positive_rate": 0, "n_trials": 1, "seed": 0}
        result = self.post("labs/bayes", request | {"compare": False})
        self.assertEqual(result["posterior"], 1)
        self.assertIsNone(result["curve"]["correct"][0])
        self.assertIsNone(result["counterfactual_posterior"])
        self.assertIsNone(result["curve"]["incorrect"])
        self.assertEqual(result["verification"]["n_eff"], 0)
        self.assertIsNone(result["verification"]["estimate"])
        response = self.client.post("/api/labs/bayes", json=request | {"prior": 0})
        self.assertEqual(response.status_code, 422)

    def test_monty_conditions_on_the_host_revealing_a_goat(self):
        request = {"n_trials": 20_000, "seed": 18}
        informed = self.post("labs/monty-hall", request | {"rule": "informed"})
        random_goat = self.post("labs/monty-hall", request | {"rule": "random_goat"})
        self.assertEqual(informed["theory"], {"switch": 2 / 3, "stay": 1 / 3})
        self.assertEqual(random_goat["theory"], {"switch": 0.5, "stay": 0.5})
        self.assertEqual(informed["N"], informed["n_eff"])
        self.assertAlmostEqual(random_goat["n_eff"] / random_goat["N"], 2 / 3, delta=0.015)
        self.assertAlmostEqual(informed["simulation"]["switch"], 2 / 3, delta=0.015)
        self.assertAlmostEqual(random_goat["simulation"]["switch"], 0.5, delta=0.015)
        self.assertEqual(random_goat["curve"][-1], random_goat["simulation"] | {
            "trials": random_goat["N"], "n_eff": random_goat["n_eff"],
        })
        self.assertEqual(self.post("labs/monty-hall", request | {"rule": "random_goat"}), random_goat)

    def test_monty_returns_null_before_any_qualifying_outcome(self):
        result = self.post("labs/monty-hall", {"rule": "random_goat", "n_trials": 1, "seed": 0})
        self.assertEqual(result["n_eff"], 0)
        self.assertEqual(result["simulation"], {"switch": None, "stay": None})
        self.assertEqual(result["curve"], [{"trials": 1, "n_eff": 0, "switch": None, "stay": None}])

    def test_ci_compares_identical_samples_with_true_t_degrees(self):
        request = {"n": 8, "confidence": 0.95, "variance_known": False, "seed": 7}
        for counterfactual, expected in (("z", 0.9091754851538676), ("wrong_df", 0.9454932616406277),
                                         ("biased_variance", 0.9373789295718511)):
            with self.subTest(counterfactual=counterfactual):
                result = self.post("labs/ci-coverage", request | {"counterfactual": counterfactual})
                correct, incorrect = result["correct"], result["incorrect"]
                self.assertEqual(result["groups"], 100)
                self.assertEqual(len(correct["intervals"]), 100)
                self.assertEqual(len(incorrect["intervals"]), 100)
                self.assertAlmostEqual(correct["theoretical_coverage"], 0.95)
                self.assertAlmostEqual(incorrect["theoretical_coverage"], expected)
                self.assertAlmostEqual(correct["observed_coverage"], sum(row["covers"] for row in correct["intervals"]) / 100)
                for right, wrong in zip(correct["intervals"], incorrect["intervals"]):
                    self.assertAlmostEqual(right["lower"] + right["upper"], wrong["lower"] + wrong["upper"])
                    self.assertLessEqual(right["lower"], wrong["lower"])
                    self.assertLessEqual(wrong["upper"], right["upper"])
                sample_variance = result["sample_variance"]
                self.assertAlmostEqual(sample_variance["mean_n"] / sample_variance["mean_n_minus_1"], 7 / 8)
                self.assertEqual(sample_variance["theoretical_n"], 7 / 8)
                self.assertEqual(sample_variance["theoretical_n_minus_1"], 1)

    def test_known_variance_ci_uses_the_requested_population_parameters(self):
        result = self.post("labs/ci-coverage", {
            "n": 4, "confidence": 0.9, "mean": 12, "sigma": 2, "seed": 7,
            "variance_known": True, "counterfactual": "none",
        })
        self.assertEqual(result["true_mean"], 12)
        self.assertIsNone(result["incorrect"])
        self.assertAlmostEqual(result["correct"]["theoretical_coverage"], 0.9)
        for row in result["correct"]["intervals"]:
            self.assertAlmostEqual(row["upper"] - row["lower"], 2 * 1.6448536269514729)
            self.assertEqual(row["covers"], row["lower"] <= 12 <= row["upper"])
        self.assertEqual(result["sample_variance"]["theoretical_n"], 3)
        self.assertEqual(result["sample_variance"]["theoretical_n_minus_1"], 4)

    def test_density_reflects_verified_item_and_actual_store_updates(self):
        item = "example-2.3.2"
        path = f"/api/mastery/{item}/density"
        response = self.client.get(path)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["knowledge_id"], item)
        self.assertEqual(body["points"][0], [0, 1])
        self.assertEqual(body["points"][-1], [1, 1])
        session = self.store.create_session("multi")["id"]
        self.store.record_attempt(session, "density-test", item, True, False, 0.8, [], [])
        updated = self.client.get(path).json()["points"]
        self.assertEqual(updated[0], [0, 0])
        self.assertEqual(updated[-1], [1, 2])
        self.assertAlmostEqual(updated[len(updated) // 2][1], 1)
        self.assertEqual(self.client.get("/api/mastery/missing/density").status_code, 404)


if __name__ == "__main__":
    unittest.main()
