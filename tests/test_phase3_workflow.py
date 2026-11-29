import asyncio
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi import FastAPI

from backend.phase2_api import phase2_router
from backend.storage import Store
from backend.teaching import identify_case


class Phase3WorkflowTests(unittest.TestCase):
    def test_an_edited_statement_does_not_inherit_cited_example_values(self):
        self.assertEqual(identify_case("原书例 2.3.2，求检测阳性后的患病概率。"), "bayes_2_3_2")
        self.assertIsNone(identify_case("例 2.3.2。患病率 10%，求检测阳性后的患病概率。"))
        self.assertIsNone(identify_case("若将原书例 2.3.2 的患病率翻倍，后验如何变化？"))

    def test_linked_experiment_mode_and_resuming_attempt(self):
        async def exercise():
            with tempfile.TemporaryDirectory() as directory:
                store = Store(Path(directory) / "workbench.db")
                app = FastAPI()
                app.include_router(phase2_router(store, config=None))
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    session = (await client.post("/api/sessions", json={})).json()
                    path = f"/api/sessions/{session['id']}"
                    changed = await client.patch(path, json={"mode": "single"})
                    self.assertEqual(changed.status_code, 200, changed.text)
                    self.assertEqual(changed.json()["mode"], "single")
                    self.assertEqual((await client.get(path)).json()["mode"], "single")
                    diagnosis = (await client.post(path + "/diagnoses", json={
                        "case": "bayes_2_3_2", "problem": "例 2.3.2",
                        "steps": [{"left": "P(A|B)", "right": "P(B|A)"}],
                        "seed": 12, "n_trials": 10000,
                    })).json()
                    self.assertEqual(diagnosis["mode"], "single")
                    self.assertEqual(diagnosis["lab_context"], {"lab": "bayes", "params": {
                        "prior": .001, "sensitivity": .95, "false_positive_rate": .002,
                        "n_trials": 10000, "seed": 12, "compare": True,
                    }})
                    self.assertNotIn("analytic_probability", diagnosis["verification"])
                    run = f"{path}/diagnoses/{diagnosis['run_id']}"
                    await client.post(run + "/hints")
                    hint_two = (await client.post(run + "/hints")).json()
                    self.assertIn("两种", hint_two["text"])
                    self.assertNotIn("全概率", hint_two["text"])
                    attempt = (await client.post(run + "/attempts", json={
                        "answers": {"relationship": "same_event", "multiply": False}, "confidence": .8,
                    })).json()
                    resumed = (await client.get(run)).json()
                    self.assertEqual(resumed["hint_level"], 2)
                    self.assertEqual([hint["level"] for hint in resumed["hints"]], [1, 2])
                    self.assertEqual(resumed["attempt"]["id"], attempt["id"])
                    self.assertTrue(resumed["attempt"]["independent"])

        asyncio.run(exercise())

    def test_ci_and_monty_launch_follow_problem_parameters(self):
        async def exercise():
            with tempfile.TemporaryDirectory() as directory:
                app = FastAPI()
                app.include_router(phase2_router(Store(Path(directory) / "workbench.db"), None))
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    session = (await client.post("/api/sessions", json={})).json()["id"]
                    path = f"/api/sessions/{session}/diagnoses"
                    ci = (await client.post(path, json={
                        "case": "ci_7_2_2", "problem": "用正态样本估计均值，总体方差未知。",
                        "steps": [{"rule": "unknown_variance_z", "text": "用 z 临界值"}],
                        "parameters": {"confidence": .95},
                    })).json()["lab_context"]
                    self.assertEqual(ci["lab"], "ci-coverage")
                    self.assertEqual(ci["params"]["n"], 8)
                    self.assertEqual(ci["params"]["confidence"], .95)
                    self.assertEqual(ci["params"]["counterfactual"], "z")
                    monty = (await client.post(path, json={
                        "problem": "三门问题中主持人不知情，随机在剩余门中开门，恰好开出羊。",
                        "steps": [{"text": "沿用知情主持人的结论。"}], "n_trials": 4000,
                    })).json()
                    self.assertIsNone(monty["verification"])
                    self.assertEqual(monty["lab_context"], {"lab": "monty-hall", "params": {
                        "rule": "random_goat", "n_trials": 4000, "seed": 20261128,
                    }})

        asyncio.run(exercise())
