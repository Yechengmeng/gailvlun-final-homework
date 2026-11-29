import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APIConnectionError

from backend.llm import LLMConfig
from scripts.hit_probbench import canonical_digest
from scripts.run_benchmark import (
    FINAL_PROMPT, GROUPS, RunLog, TrackedClient, benchmark, gradeable_prediction, public_case, run_pair,
)


def completion(content="", calls=None):
    return SimpleNamespace(
        model="deepseek-flash", system_fingerprint=None,
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content, tool_calls=calls),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=5, total_tokens=8),
    )


class BenchmarkRunnerTests(unittest.TestCase):
    config = LLMConfig("https://example.org/v1", "fake-private-key", "deepseek-flash")
    case = {
        "id": "test-only",
        "chain": "private label",
        "category": "private category",
        "source": "private source",
        "public": {
            "problem": "题目内容",
            "steps": ["第一步", "第二步"],
            "request": {"n_trials": 25, "seed": 12},
            "answer_fields": ["probability"],
        },
        "reference": {"first_error_line": 3, "answer": 42},
    }

    def test_bare_uses_only_public_inputs_and_final_prediction(self):
        calls = []

        def fake_call(**kwargs):
            calls.append(kwargs)
            return completion(json.dumps({
                "disposition": "correct", "first_error_line": None,
                "answers": {"probability": "1/2"}, "citations": [],
                "missing_conditions": [], "diagnosis": self.config.api_key,
            }))

        with patch("scripts.run_benchmark.make_client", return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_call)), close=lambda: None,
        )):
            row = run_pair("bare", self.case, "sealed-test", self.config)

        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["prediction"]["answers"], {"probability": "1/2"})
        self.assertEqual(row["metrics"]["model_calls"], 1)
        self.assertEqual(row["metrics"]["total_tokens"], 8)
        self.assertEqual(row["evidence"], [])
        self.assertEqual(len(calls), 1)
        self.assertNotIn("tools", calls[0])
        self.assertEqual(json.loads(calls[0]["messages"][1]["content"]), public_case(self.case))
        self.assertNotIn(self.config.api_key, json.dumps(row))
        self.assertNotIn("test-only", calls[0]["messages"][1]["content"])
        self.assertNotIn("private", calls[0]["messages"][1]["content"])

    def test_transport_retry_is_counted_but_key_excluded(self):
        request = httpx.Request("POST", "https://example.org")
        attempt = APIConnectionError(message=self.config.api_key, request=request)
        with patch("scripts.run_benchmark.sleep"):
            upstream = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(
                    side_effect=[attempt, completion("{}")],
                ))),
                close=lambda: None,
            )
            tracked = TrackedClient(upstream)
            tracked.create()
        self.assertEqual(tracked.metrics()["transport_attempts"], 2)
        self.assertEqual(tracked.metrics()["transport_retries"], 1)
        self.assertEqual(tracked.metrics()["model_calls"], 1)
        self.assertFalse(tracked.failed)
        self.assertNotIn(self.config.api_key, json.dumps(tracked.calls))

    def test_log_recovers_only_torn_tail_and_rejects_duplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            key = ("bare", "test-only")
            row = {"group": key[0], "case_id": key[1], "setup_id": "frozen",
                   "status": "ok", "model": "deepseek-flash", "input_sha256": "sha", "schema_version": 1}
            journal = RunLog(path, "frozen", {key: "sha"})
            journal.append(row)
            with self.assertRaises(ValueError):
                journal.append(row)
            with path.open("ab") as file:
                file.write(b'{"case_id":"torn')
            self.assertEqual(RunLog(path, "frozen", {key: "sha"}).completed, {key})
            self.assertEqual(json.loads(path.read_bytes()), row)
            with self.assertRaises(ValueError):
                RunLog(path, "different", {key: "sha"})

    def test_unparseable_and_nonfinite_final_answers_are_invalid(self):
        with self.assertRaises(ValueError):
            gradeable_prediction('{"disposition": "wrong","first_error_line": true}')
        with self.assertRaises(ValueError):
            gradeable_prediction('{"disposition":"correct","first_error_line":null,"answers":{"p":1e900}}')

    def test_requires_explicit_first_error_line_and_accepts_decision_scalars(self):
        with self.assertRaisesRegex(ValueError, "first error line"):
            gradeable_prediction('{"disposition":"correct","answers":{"reject_h0":false}}')
        prediction = gradeable_prediction(
            '{"disposition":"correct","first_error_line":null,"answers":{"reject_h0":false,"p":"1/e"}}'
        )
        self.assertIsNone(prediction["first_error_line"])
        self.assertIs(prediction["answers"]["reject_h0"], False)
        self.assertEqual(prediction["answers"]["p"], "1/e")

    def test_four_arms_share_final_input_and_resume_without_duplicate_calls(self):
        calls = []
        case = self.case | {"public": self.case["public"] | {
            "problem": "给定患病率、灵敏度和假阳性率，求阳性后的患病概率。",
            "request": {"parameters": {"prior": 0.1, "sensitivity": 0.8, "false_positive_rate": 0.2}},
        }}
        expected_public = public_case(case)

        def fake_call(**kwargs):
            calls.append(kwargs)
            messages = kwargs["messages"]
            prompt = messages[0]["content"]
            if prompt.startswith("Return JSON only with case and query."):
                return completion('{"case":"bayes_2_3_2","query":"贝叶斯公式"}')
            options = kwargs.get("tools", [])
            tool_names = {entry["function"]["name"] for entry in options}
            if "search_textbook" in tool_names and messages[-1]["role"] != "tool":
                payload = {"name": "search_textbook", "arguments": '{"query":"贝叶斯公式","limit":1}'}
                call = SimpleNamespace(
                    id="test-tool", function=SimpleNamespace(**payload),
                    model_dump=lambda **_: {"id": "test-tool", "type": "function", "function": payload},
                )
                return completion(calls=[call])
            if prompt == FINAL_PROMPT:
                return completion('{"disposition":"correct","first_error_line":null,"answers":{"probability":"1/2"}}')
            return completion("{}")

        with tempfile.TemporaryDirectory() as directory, patch("scripts.run_benchmark.make_client") as factory:
            factory.side_effect = lambda config: SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=fake_call)), close=lambda: None,
            )
            output = Path(directory)
            self.assertEqual(benchmark([case], {"setup_id": "sealed-test"}, self.config, output, 4), 0)
            rows = {row["group"]: row for row in (
                json.loads(line) for line in (output / "runs.jsonl").read_text(encoding="utf-8").splitlines()
            )}
            call_count = len(calls)
            self.assertEqual(benchmark([case], {"setup_id": "sealed-test"}, self.config, output, 4), 0)

        self.assertEqual(len(calls), call_count)
        self.assertEqual(set(rows), set(GROUPS))
        final_calls = [call for call in calls if call["messages"][0]["content"] == FINAL_PROMPT]
        self.assertEqual(len(final_calls), 4)
        for call in final_calls:
            self.assertEqual(json.loads(call["messages"][1]["content"]), expected_public)
            self.assertNotIn("tools", call)
        self.assertEqual({row["input_sha256"] for row in rows.values()}, {canonical_digest(expected_public)})
        self.assertEqual({row["status"] for row in rows.values()}, {"ok"})
        self.assertEqual(rows["bare"]["metrics"]["tool_calls"], 0)
        self.assertEqual({item["tool"] for item in rows["textbook_rag"]["evidence"]}, {"search_textbook"})
        self.assertTrue(any(len(call.get("tools", [])) == 4 for call in calls))
        self.assertEqual({item["tool"] for item in rows["multi_agent"]["evidence"] if "tool" in item}, {
            "search_textbook", "audit_steps", "verify_case", "public_variant",
        })


if __name__ == "__main__":
    unittest.main()
