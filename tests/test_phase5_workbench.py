from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient


class WorkbenchTests(unittest.TestCase):
    def test_alternate_inputs_preserve_lab_and_change_the_retest_condition(self):
        from backend.main import create_app

        with TemporaryDirectory() as temp, TestClient(create_app(db_path=Path(temp) / "test.db")) as client:
            session = client.post("/api/sessions", json={}).json()["id"]
            prefix = f"/api/sessions/{session}/diagnoses"
            for case, parameters, expected_variant in (
                ("sampling_distribution", {"replace": True}, "sampling-without-replacement"),
                ("exponential_extrema", {"statistic": "max"}, "min-replaces-max"),
                ("normal_mean_test", {"n": 3, "sigma_known": False}, "right-tail-t-test"),
            ):
                run = client.post(prefix, json={"case": case, "problem": "核对参数", "parameters": parameters}).json()
                self.assertEqual(run["variant"]["id"], expected_variant)
                if case == "normal_mean_test":
                    power = client.post("/api/labs/power", json=run["lab_context"]["params"]).json()
                    self.assertAlmostEqual(power["metrics"]["critical"]["upper"], 4.3026527297)
                    self.assertFalse(power["parameters"]["sigma_known"])

    def test_chain3_and_4_textbook_records_and_practice_bank(self):
        from backend.practice import _question_bank
        from backend.tools.textbook import get_item

        ids = (
            "distribution-binomial", "distribution-hypergeometric", "distribution-exponential", "exponential-memoryless",
            "transform-one-variable", "transform-square", "sum-convolution", "extrema-independent",
            "test-errors", "mean-test-z", "mean-test-t", "test-p-value",
        )
        for item_id in ids:
            with self.subTest(item_id=item_id):
                item = get_item(item_id)
                self.assertTrue(item["verified"])
                self.assertIn(item["chain"], (3, 4))
                self.assertEqual(item["pdf_page"], item["printed_page"] + 12)
                self.assertTrue(item["prerequisite_ids"] and item["conditions"])
        bank = _question_bank()
        self.assertEqual({q["id"] for q in bank if q["human_review"]}, {"screening", "mean-unknown"})
        self.assertEqual([get_item(q["knowledge_id"])["chain"] for q in bank[:4]], [1, 2, 3, 4])

    def test_retest_only_run_has_no_hints(self):
        from backend.main import create_app

        with TemporaryDirectory() as temp, TestClient(create_app(db_path=Path(temp) / "workbench.db")) as client:
            session = client.post("/api/sessions", json={}).json()["id"]
            endpoint = f"/api/sessions/{session}/diagnoses"
            opened = client.post(endpoint, json={"case": "normal_mean_test", "variant_only": True}).json()
            self.assertTrue(opened["retest_only"])
            self.assertEqual(opened["variant"]["id"], "right-tail-mean-test")
            self.assertEqual(client.post(f"{endpoint}/{opened['run_id']}/hints").status_code, 409)

    def test_single_workbench_keeps_model_free_tests_and_daily_storage(self):
        from backend.main import create_app

        with TemporaryDirectory() as temp:
            db = Path(temp) / "app.db"
            with TestClient(create_app(db_path=db, config=None)) as client:
                self.assertEqual(client.get("/api/runtime").json(), {"model_available": False})
                self.assertEqual(client.post("/api/runtime/reset-demo").status_code, 404)
                session = client.post("/api/sessions", json={}).json()
                attempt = client.post(f"/api/sessions/{session['id']}/diagnoses", json={
                    "derivation": "x+x=2*x",
                })
                self.assertEqual(attempt.status_code, 201)
                self.assertEqual(attempt.json()["audit"]["steps"][0]["status"], "green")
            with TestClient(create_app(db_path=db, config=None)) as reopened:
                self.assertEqual(reopened.get("/api/sessions").json()["sessions"][0]["id"], session["id"])

    def test_new_chains_reach_textbook_experiment_and_unhinted_mastery(self):
        from backend.main import create_app

        samples = (
            ("sampling_distribution", "无放回抽样", ["4/10 = 2/5", "取到的红球数 X 服从二项分布"],
             "sampling_binomial", "distribution-hypergeometric", 68, "sampling", "sampling",
             {"model": "binomial", "probability": "3/8"}),
            ("normal_mean_test", "总体标准差为 5，样本均值为 12，检验 H₀: μ=10 与 H₁: μ≠10，显著性水平 0.05。", ["(12-10)/(5/sqrt(25)) = 2", "双侧拒绝域：|Z| > z_{0.05}"],
             "test_critical_tail", "mean-test-z", 213, "power", "test",
             {"critical": "1.645", "pvalue": "0.0359", "reject": True}),
        )
        with TemporaryDirectory() as directory, TestClient(create_app(db_path=Path(directory) / "test.db")) as client:
            session = client.post("/api/sessions", json={}).json()["id"]
            prefix = f"/api/sessions/{session}/diagnoses"
            for case, problem, steps, cause, source_id, page, lab, group, answers in samples:
                with self.subTest(case=case):
                    response = client.post(prefix, json={"case": case, "problem": problem, "steps": steps})
                    self.assertEqual(response.status_code, 201, response.text)
                    run = response.json()
                    self.assertEqual(run["audit"]["first_error_line"], 2)
                    self.assertEqual(run["audit"]["steps"][1]["error_code"], cause)
                    self.assertTrue(run["textbook"]["case_reference"]["verified"])
                    self.assertEqual(run["textbook"]["case_reference"]["id"], source_id)
                    original = client.get(f"/api/textbook/pages/{page}")
                    self.assertEqual(original.headers["content-type"], "image/png")
                    self.assertEqual(run["lab_context"]["lab"], lab)
                    self.assertEqual(run["flipper_context"]["group"], group)
                    paired = client.post("/api/tools/flipper", json=run["flipper_context"])
                    self.assertEqual(paired.status_code, 200, paired.text)
                    self.assertNotIn("analytic_answer", run["verification"])
                    path = f"{prefix}/{run['run_id']}"
                    for expected in range(1, 5):
                        hint = client.post(f"{path}/hints").json()
                        self.assertEqual(hint["level"], expected)
                    self.assertEqual(hint["verification"]["badge"], "模拟与理论相容")
                    if lab == "power":
                        self.assertEqual(set(hint["verification"]["checks"]), {"alpha", "power"})
                        result = client.post("/api/labs/power", json=run["lab_context"]["params"]).json()
                        self.assertAlmostEqual(result["counterfactual"]["alpha"], .10)
                    grade = client.post(f"{path}/attempts", json={"answers": answers, "confidence": .8})
                    self.assertEqual(grade.status_code, 201, grade.text)
                    self.assertTrue(grade.json()["correct"] and grade.json()["independent"])
            self.assertEqual(len(client.get("/api/review-queue").json()["items"]), 2)
            self.assertEqual(client.get("/api/calibration").json()["count"], 2)
            self.assertEqual([item["alpha"] for item in client.get("/api/mastery").json()["items"]], [2, 2])
