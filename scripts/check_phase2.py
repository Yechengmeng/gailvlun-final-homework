"""Run deterministic Phase 2 checks, then optional live model regressions."""

import argparse
import asyncio
import json
import random
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from math import isclose
from pathlib import Path

import httpx
from fastapi import FastAPI

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from backend.agents import decode_object, redact
from backend.llm import load_config, make_client, safe_error
from backend.phase2_api import phase2_router
from backend.storage import Store
from backend.teaching import variant_definition

CASES_PATH = ROOT / "eval" / "dev_cases" / "dev_cases.json"
DEFAULT_REPORT = ROOT / "data" / "cache" / "phase2_report.json"


async def exercise(app, store, case, mode, live):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        session_response = await client.post("/api/sessions", json={"mode": mode})
        session_response.raise_for_status()
        session = session_response.json()["id"]
        base = f"/api/sessions/{session}"
        inputs = {key: case[key] for key in ("case", "problem", "steps", "context") if key in case}
        diagnosis_response = await client.post(f"{base}/diagnoses", json=inputs | case.get("verify", {}))
        diagnosis_response.raise_for_status()
        diagnosis = diagnosis_response.json()
        run_id = diagnosis["run_id"]
        run = f"{base}/diagnoses/{run_id}"
        expected = case["expected"]
        notes = []

        def expect(predicate, message):
            if not predicate:
                notes.append(message)

        verdict = diagnosis["audit"]
        first_error = verdict["first_error_line"]
        statuses = [step["status"] for step in verdict["steps"]]
        expect(first_error == expected["first_error_line"], f"首错行应为 {expected['first_error_line']!r}")
        expect(statuses == expected["statuses"], f"状态应为 {expected['statuses']!r}")
        verification = diagnosis["verification"] or {}
        badge = verification.get("badge")
        expect(badge == expected["badge"], f"徽章应为 {expected['badge']!r}")
        expect(verification.get("initial_badge") == expected.get("initial_badge"), "初始徽章不符")
        variant = (diagnosis["variant"] or {}).get("id")
        expect(variant == expected["variant"], f"变式应为 {expected['variant']!r}")
        gold = case.get("standard_answer")
        if gold and "analytic_probability" in gold:
            saved = store.get_diagnosis(session, run_id)["_verification"]
            expect(saved is not None and isclose(
                saved["analytic_probability"], gold["analytic_probability"], rel_tol=1e-12, abs_tol=1e-12,
            ), "解析概率与代码答案不符")
        if variant:
            responses = [await client.post(f"{run}/hints") for _ in range(4)]
            expect([response.json().get("level") for response in responses] == [1, 2, 3, 4], "四级提示未逐级推进")
            _, answers = variant_definition(variant)
            answers = answers | case.get("retest_override", {})
            target = not case.get("retest_override")
            attempt = await client.post(f"{run}/attempts", json={"answers": answers, "confidence": .95})
            attempt.raise_for_status()
            record = attempt.json()
            expect(record["correct"] is target and record["independent"], "独立变式判分不符")
            progress = (await client.get(f"/api/mastery/{diagnosis['knowledge_id']}")).json()
            expect((progress["alpha"], progress["beta"]) == ((2, 1) if target else (1, 2)), "Beta 更新不符")

        events = (await client.get(f"{base}/trace", params={"run_id": run_id})).json()["events"]
        expect(bool(events) and all(event["mode"] == mode and event["duration_ms"] >= 0 for event in events),
               "轨迹缺少模式或耗时")
        actors = {event["actor"] for event in events}
        planned = {"Planner", "Textbook", "Diagnostic", "Tutor"}
        if variant:
            planned.update({"Solver/Verifier", "Assessor"})
        expect(planned <= actors if mode == "multi" else actors == {"SingleAgent"}, "轨迹角色不完整")
        if expected.get("initial_badge"):
            expect(any(event["event"] == "revision" and event["revision"] for event in events), "缺少已证实修订的轨迹")
        model_events = [event for event in events if event["event"] == "model_response"]
        dispatched = {(event["actor"], event["arguments"]["name"])
                      for event in events if event["event"] == "tool_dispatched"}
        native_audit = ("Diagnostic" if mode == "multi" else "SingleAgent", "audit_steps") in dispatched
        if live:
            expect(bool(model_events) and any(event["tokens"] for event in model_events), "轨迹缺少模型响应或 token")
            expect(native_audit, "模型未成功执行原生 audit_steps 调用")
            if mode == "multi":
                native_stages = {("Textbook", "search_textbook")}
                if variant:
                    native_stages.update({("Solver/Verifier", "verify_case"), ("Assessor", "public_variant")})
                expect(native_stages <= dispatched, "多 Agent 缺少成功执行的原生工具阶段")
            expect(not diagnosis["model"]["failures"], "存在模型或工具轮次错误")

        return {
            "id": case["id"], "mode": mode, "passed": not notes, "notes": notes,
            "first_error_line": first_error, "statuses": statuses, "badge": badge,
            "initial_badge": verification.get("initial_badge"),
            "variant": variant, "model_calls": diagnosis["model"]["calls"],
            "model_failures": diagnosis["model"]["failures"], "native_audit": native_audit,
            "native_tools": [list(item) for item in sorted(dispatched)],
            "token_total": sum((event["tokens"] or {}).get("total", 0) or 0 for event in model_events),
            "trace_events": len(events),
        }


def run_case(case, mode, config):
    with tempfile.TemporaryDirectory() as temp:
        store = Store(Path(temp) / "case.db")
        app = FastAPI()
        app.include_router(phase2_router(store, config))
        try:
            return asyncio.run(exercise(app, store, case, mode, config is not None))
        except Exception as error:
            detail = redact(str(error), config)
            return {"id": case["id"], "mode": mode, "passed": False, "notes": [f"{type(error).__name__}: {detail[:400]}"]}


def blind_relabel(cases, config):
    """One independent model request using only source questions and student lines."""
    inputs = [
        {"id": case["id"], "problem": case["problem"], "steps": [
            {key: step[key] for key in ("line", "text", "left", "right", "expr") if key in step}
            for step in case["steps"]
        ]} for case in cases
    ]
    client = make_client(config, timeout=75)
    try:
        response = client.chat.completions.create(
            model=config.model, max_tokens=5000, messages=[
                {"role": "system", "content": (
                    "你是独立复核员。只依据题干和步骤，对每题标出第一处可确认的错误行。"
                    "前提缺失但可补时，不将它当作确定错步。给出是否需补充题目条件的布尔值。"
                    "直接输出一个 JSON 对象，格式为 "
                    '{"labels":[{"id":"原编号","first_error_line":2或null,"needs_clarification":true或false}]}。'
                    "每个输入 id 必须恰好出现一遍。不输出答案或推导。"
                )},
                {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
            ],
        )
        result = decode_object(response.choices[0].message.content)
        raw_labels = result.get("labels")
        if not isinstance(raw_labels, list):
            return {"status": "failed", "detail": "独立复标未返回 labels 数组。"}
        labels = {}
        valid_ids = {case["id"] for case in cases}
        for label in raw_labels:
            if not isinstance(label, dict) or label.get("id") not in valid_ids:
                continue
            first = label.get("first_error_line")
            clarification = label.get("needs_clarification")
            if (first is None or type(first) is int) and type(clarification) is bool:
                labels[label["id"]] = {"first_error_line": first, "needs_clarification": clarification}
        discrepancies = []
        for case in cases:
            gold = {
                "first_error_line": case["expected"]["first_error_line"],
                "needs_clarification": case["group"] == "条件不明确",
            }
            if labels.get(case["id"]) != gold:
                discrepancies.append({"id": case["id"], "expected": gold, "second_label": labels.get(case["id"])})
        sample = sorted(random.Random(20_261_128).sample(sorted(valid_ids), max(1, len(valid_ids) // 5)))
        return {"status": "complete" if len(labels) == len(cases) else "partial", "labels": labels,
                "discrepancies": discrepancies, "audit_sample_ids": sample}
    except Exception as error:
        return {"status": "failed", "detail": safe_error(error, config)}
    finally:
        client.close()


def run_regression(cases, config, workers):
    jobs = [(case, mode) for mode in ("multi", "single") for case in cases]
    if config is None:
        result = [run_case(case, mode, None) for case, mode in jobs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            result = list(executor.map(lambda job: run_case(*job, config), jobs))
    for mode in ("multi", "single"):
        rows = [row for row in result if row["mode"] == mode]
        passed = sum(row["passed"] for row in rows)
        tokens = sum(row.get("token_total", 0) for row in rows)
        print(f"{'LIVE' if config else 'OFFLINE'} {mode}: {passed}/{len(rows)}, tokens={tokens}", flush=True)
        for row in rows:
            if not row["passed"]:
                print(f"  {row['id']}: {' / '.join(row['notes'] + row.get('model_failures', []))}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Skip paid live model runs and independent relabeling.")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    options = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_phase2*.py")
    tests = unittest.TextTestRunner(verbosity=1).run(suite)
    if not tests.wasSuccessful():
        return 1

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    if not 8 <= len(cases) <= 12 or not all("standard_answer" in case for case in cases):
        raise ValueError("开发回归集须有 8–12 道含代码答案记录的样例。")
    offline = run_regression(cases, None, 1)
    report = {"unit_tests": tests.testsRun, "offline": offline, "live": [], "independent_relabel": {"status": "skipped"}}
    config = None if options.offline else load_config()
    if config and all(row["passed"] for row in offline):
        print("LIVE: running both modes against local .env configuration.", flush=True)
        report["live"] = run_regression(cases, config, options.workers)
        report["independent_relabel"] = blind_relabel(cases, config)
        print("Independent relabel:", report["independent_relabel"]["status"], flush=True)
    elif not options.offline:
        print("LIVE: skipped. Check local .env and offline results.", flush=True)
    options.report.parent.mkdir(parents=True, exist_ok=True)
    options.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {options.report}", flush=True)
    return int(not all(row["passed"] for row in report["offline"] + report["live"]) or
               (config is not None and report["independent_relabel"]["status"] != "complete"))


if __name__ == "__main__":
    raise SystemExit(main())
