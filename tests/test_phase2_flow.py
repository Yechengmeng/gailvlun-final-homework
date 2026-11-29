import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import APIConnectionError

from backend.agents import Workflow
from backend.llm import LLMConfig
from backend.phase2_api import phase2_router
from backend.storage import Store
from backend.teaching import grade_variant, public_variant


class Phase2FlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(Path(self.temp.name) / "test.db")
        app = FastAPI()
        app.include_router(phase2_router(self.store, config=None))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_wrong_line_to_unassisted_retest(self):
        session = self.client.post("/api/sessions", json={}).json()["id"]
        base = f"/api/sessions/{session}"
        response = self.client.post(f"{base}/diagnoses", json={
            "case": "bayes_2_3_2",
            "problem": "教材例 2.3.2，问检测阳性后患病的概率。",
            "steps": [
                {"line": 1, "left": "0.001*0.95", "right": "0.00095"},
                {"line": 2, "text": "P(A|B)=P(B|A)", "rule": "conditional_direction"},
            ],
        })
        self.assertEqual(response.status_code, 201, response.text)
        run = response.json()
        path = f"{base}/diagnoses/{run['run_id']}"
        self.assertEqual(run["audit"]["first_error_line"], 2)
        self.assertEqual(run["verification"]["badge"], "有效样本不足")
        self.assertNotIn("analytic_answer", run["verification"])
        self.assertNotIn("answer", run["variant"])
        self.assertEqual(self.client.post(f"{path}/hints").json()["level"], 1)
        self.assertEqual(self.client.post(f"{path}/hints").json()["level"], 2)
        invalid = self.client.post(f"{path}/attempts", json={
            "answers": {"relationship": "", "multiply": False}, "confidence": 0.8,
        })
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(self.client.get("/api/mastery").json()["items"], [])
        payload = {"answers": {"relationship": "same_event", "multiply": False}, "confidence": 0.8}
        attempt = self.client.post(f"{path}/attempts", json=payload)
        self.assertEqual(attempt.status_code, 201, attempt.text)
        self.assertTrue(attempt.json()["correct"])
        self.assertTrue(attempt.json()["independent"])
        self.assertEqual(self.client.post(f"{path}/attempts", json=payload).json()["id"], attempt.json()["id"])
        mastery = self.client.get("/api/mastery").json()["items"]
        self.assertEqual((mastery[0]["alpha"], mastery[0]["beta"]), (2, 1))
        trace = self.client.get(f"{base}/trace", params={"run_id": run["run_id"]}).json()["events"]
        self.assertTrue({
            "Planner", "Textbook", "Diagnostic", "Tutor", "Solver/Verifier", "Assessor",
        }.issubset({event["actor"] for event in trace}))
        verification = next(event for event in trace if event["event"] == "verify_case")
        self.assertGreaterEqual(verification["duration_ms"], 0)
        self.assertNotIn("analytic_answer", verification["output"])
        self.assertEqual(self.client.post(f"{path}/hints").json()["level"], 3)
        self.assertIn("analytic_answer", self.client.post(f"{path}/hints").json()["verification"])
        revealed = self.client.get(f"{base}/trace", params={"run_id": run["run_id"]}).json()["events"]
        self.assertIn("analytic_answer", next(event for event in revealed if event["event"] == "verify_case")["output"])
        self.assertGreaterEqual(len(self.client.get(base).json()["messages"]), 4)

    def test_variant_scoring_with_numeric_and_partial_answers(self):
        self.assertEqual(public_variant("ci_7_2_2")["id"], "mean-ci-known")
        answers = {"method": "z", "lower": "10.04", "upper": "13.96"}
        self.assertTrue(grade_variant("mean-ci-known", answers)["correct"])
        self.assertFalse(grade_variant("mean-ci-known", answers | {"lower": "10.03"})["correct"])
        self.assertIsNone(grade_variant("mean-ci-known", {"method": "z", "lower": "?"})["correct"])

    def test_verified_textbook_and_mode_switch(self):
        response = self.client.get("/api/textbook/items", params={"q": "例 2.3.2"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["matches"][0]["pdf_page"], 46)
        missing = self.client.get("/api/textbook/items/not-an-item")
        self.assertEqual(missing.status_code, 404)
        session = self.client.post("/api/sessions", json={"mode": "multi"}).json()["id"]
        response = self.client.post(f"/api/sessions/{session}/diagnoses", json={
            "case": "sample_variance",
            "mode": "single",
            "problem": "求样本方差作为总体方差的无偏估计。",
            "steps": [{"line": 1, "rule": "sample_variance_n", "text": "样本方差除以 n"}],
        })
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["mode"], "single")
        self.assertEqual(response.json()["audit"]["first_error_line"], 1)
        path = f"/api/sessions/{session}/diagnoses/{response.json()['run_id']}/attempts"
        shown_answer = {"answers": {"method": "n", "known_mean": True}, "used_hint": True}
        result = self.client.post(path, json=shown_answer)
        self.assertTrue(result.json()["correct"], result.text)
        self.assertFalse(result.json()["independent"])
        self.assertEqual(self.client.get("/api/mastery").json()["items"], [])

    def test_asserted_facts_and_misconfigured_offline_vision(self):
        session = self.client.post("/api/sessions", json={}).json()["id"]
        path = f"/api/sessions/{session}/diagnoses"
        self.assertEqual(self.client.post(path, json={"image_data_url": "https://remote/image.png"}).status_code, 422)
        response = self.client.post(path, json={
            "case": "reused_alarm", "problem": "第二次报警完全复用第一次结果。",
            "context": {"facts": {"independent": True}},
            "steps": [{"line": 1, "rule": "event_independence", "left": "P(AB)", "right": "P(A)*P(B)"}],
        })
        self.assertEqual(response.json()["audit"]["first_error_line"], 1)

    def test_no_numeric_preset_for_unsupported_alarm_question(self):
        session = self.client.post("/api/sessions", json={}).json()["id"]
        response = self.client.post(f"/api/sessions/{session}/diagnoses", json={
            "problem": "质检屏幕复用第一次报警。题目没给任何先验率和误报率，能求阳性产品的次品概率吗？",
            "steps": [{"line": 1, "text": "缺少检测率和次品率。"}],
        })
        body = response.json()
        self.assertEqual(response.status_code, 201, body)
        self.assertIsNone(body["verification"])
        self.assertIsNone(body["variant"])

    def test_model_transcription_cannot_overrule_original_equation(self):
        session = self.store.create_session("multi")["id"]
        workflow = Workflow(self.store, session, "multi", config=None)
        result = workflow.checked_audit(
            [{"line": 1, "text": "1+1=2"}, {"line": 2, "text": "下一句"}],
            [{"line": 1, "left": "1+1", "right": "3"},
             {"line": 2, "left": "3", "right": "4"}],
            {}, {}, False,
        )
        self.assertIsNone(result["first_error_line"])
        self.assertEqual(result["steps"][0]["status"], "green")
        self.assertEqual(result["steps"][1]["status"], "unverified")
        self.assertEqual(result["steps"][1]["model_judgment"]["proposed_status"], "red")

    def test_transient_connection_error_is_retried_and_traced(self):
        session = self.store.create_session("multi")["id"]
        config = LLMConfig("https://example.invalid/v1", "test-placeholder", "test-model")
        workflow = Workflow(self.store, session, "multi", config)
        attempts = []

        def complete(**kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                raise APIConnectionError(request=httpx.Request("POST", config.base_url))
            return SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"ok":true}', tool_calls=[]))],
            )

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
        self.assertEqual(workflow.model_turn(client, "Planner", "JSON", "test", set()), {"ok": True})
        self.assertEqual(workflow.model_calls, 2)
        self.assertFalse(workflow.model_failures)
        self.assertEqual([row["event"] for row in self.store.get_trace(session)], ["model_retry", "model_response"])


if __name__ == "__main__":
    unittest.main()
