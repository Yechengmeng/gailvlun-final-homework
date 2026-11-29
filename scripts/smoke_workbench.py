"""Exercise the workbench with local calculations and an isolated SQLite database."""

import argparse
from datetime import datetime, timedelta
from fractions import Fraction
from math import comb, exp, isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import pymupdf
from fastapi.testclient import TestClient
from scipy.stats import norm, ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))


def checked(response, status=200):
    assert response.status_code == status, (response.request.url.path, response.status_code, response.text)
    return response.json()


def diagnosis_smoke(client):
    ci_margin = Fraction(str(round(norm.isf(.025), 2)))
    critical = round(norm.isf(.05), 3)
    pvalue = 1 - Fraction(str(round(norm.cdf(1.8), 4)))
    cases = (
        ("bayes_2_3_2", "患病为 A，检测阳性为 B。患病率 0.1%，灵敏度 95%，假阳性率 0.2%。求阳性后患病概率。",
         "0.001 * 0.95 = 0.00095\nP(A|B) = P(B|A)", "conditional_direction", 46, "有效样本不足",
         "alarm-reuse", {"relationship": "same_event", "multiply": False}),
        ("ci_7_2_2", "原书例 7.2.2。方差未知的正态总体有 8 个观测，求 99% 双侧均值置信区间。",
         "sqrt(0.04) = 0.2\n用 z 临界值构造均值置信区间", "unknown_variance_z", 199, "模拟与理论相容",
         "mean-ci-known", {"method": "z", "lower": str(12 - ci_margin), "upper": str(12 + ci_margin)}),
        ("sampling_distribution", "4 红 6 白，不放回随机抽 3 个，求恰好抽中 2 个红球的概率。",
         "4/10 = 2/5\n取到的红球数 X 服从二项分布", "sampling_binomial", 68, "模拟与理论相容",
         "sampling-with-replacement", {"model": "binomial", "probability": str(comb(3, 2) * Fraction(1, 2)**3)}),
        ("normal_mean_test", "正态总体标准差为 5，抽取 25 个观测，样本均值为 12。用显著性水平 0.05 检验 H₀: μ=10 与 H₁: μ≠10。",
         "(12-10)/(5/sqrt(25)) = 2\n双侧拒绝域：|Z| > z_{0.05}", "test_critical_tail", 213, "模拟与理论相容",
         "right-tail-mean-test", {"critical": str(critical), "pvalue": str(pvalue), "reject": pvalue < .05}),
    )
    session = checked(client.post("/api/sessions", json={"mode": "multi"}), 201)["id"]
    base = f"/api/sessions/{session}/diagnoses"
    links = {
        "bayes_2_3_2": ("bayes", "alarm"), "ci_7_2_2": ("ci-coverage", "interval"),
        "sampling_distribution": ("sampling", "sampling"), "normal_mean_test": ("power", "test"),
    }
    pages = set()
    for case, problem, derivation, cause, page, badge, variant, answers in cases:
        run = checked(client.post(base, json={"case": case, "problem": problem, "derivation": derivation}), 201)
        route = f"{base}/{run['run_id']}"
        assert run["audit"]["first_error_line"] == 2 and run["audit"]["steps"][1]["error_code"] == cause, case
        source = run["textbook"]["case_reference"]
        assert source["verified"] and (source["printed_page"], source["pdf_page"]) == (page - 12, page), case
        pages.add(page)
        assert run["variant"]["id"] == variant and run["variant"]["changed_condition"], case
        assert "analytic_answer" not in run["verification"] and "answer" not in run["variant"], case
        lab, group = links[case]
        assert run["flipper_context"]["group"] == group and run["lab_context"]["lab"] == lab, case
        checked(client.post("/api/tools/flipper", json=run["flipper_context"]))
        if lab != "sampling":
            checked(client.post(f"/api/labs/{lab}", json=run["lab_context"]["params"]))
        for level in range(1, 5):
            hint = checked(client.post(f"{route}/hints"))
            assert hint["level"] == level and bool(hint.get("verification")) == (level == 4), case
        assert hint["verification"]["badge"] == badge, case
        payload = {"answers": answers, "used_hint": False, "confidence": .8}
        grade = checked(client.post(f"{route}/attempts", json=payload), 201)
        assert grade["correct"] and grade["independent"] and not grade["used_hint"], (case, grade)
        assert checked(client.get(route))["attempt"]["id"] == grade["id"]
    mastery = checked(client.get("/api/mastery"))["items"]
    assert len(mastery) == len(cases) and all((row["alpha"], row["beta"]) == (2, 1) for row in mastery)
    assert checked(client.get("/api/calibration"))["count"] == len(cases)
    assert len(checked(client.get("/api/review-queue"))["items"]) == len(cases)
    print("PASS: four diagnosed first errors, four-level original hints, independent retests, mastery, calibration, queue.")
    return pages


def page_smoke(client, pages):
    with pymupdf.open(ROOT / "[HIT教材]概率论与数理统计第三版.pdf") as textbook:
        for page in sorted(pages):
            response = client.get(f"/api/textbook/pages/{page}")
            expected = textbook[page - 1].get_pixmap(dpi=144, alpha=False).tobytes("png")
            assert response.status_code == 200 and response.headers["content-type"] == "image/png"
            assert response.content == expected, page
    print("PASS: exact textbook PNG matches for diagnosis pages", ", ".join(map(str, sorted(pages))))


def tools_smoke(client):
    def post(tool, fields):
        return checked(client.post(f"/api/{tool}", json=fields))

    quantile = post("tools/quantile", {"distribution": "z", "operation": "critical", "side": "two", "value": .05})
    lower, upper = quantile["critical_values"]
    assert isclose(upper, norm.isf(.025)) and isclose(lower, -upper)
    bayes = post("labs/bayes", {"prior": .001, "compare": True})
    changed = post("labs/bayes", {"prior": .01, "compare": True})
    assert changed["posterior"] > bayes["posterior"] and bayes["counterfactual_posterior"] > bayes["posterior"]
    for rule, probability in (("informed", Fraction(2, 3)), ("random_goat", Fraction(1, 2))):
        assert isclose(post("labs/monty-hall", {"rule": rule})["theory"]["switch"], probability)
    for confidence in (.95, .99):
        coverage = post("labs/ci-coverage", {"n": 8, "confidence": confidence, "counterfactual": "z"})
        assert len(coverage["correct"]["intervals"]) == 100
        assert isclose(coverage["correct"]["theoretical_coverage"], confidence)
        assert coverage["incorrect"]["theoretical_coverage"] < confidence
    for alpha in (.05, .1):
        power = post("labs/power", {"n": 25, "alpha": alpha, "effect": .4, "compare": True})
        assert isclose(power["metrics"]["alpha"], alpha) and isclose(power["counterfactual"]["alpha"], 2 * alpha)
    for case, expected in (("square_transform", 2 * norm.cdf(1) - 1), ("exponential_extrema", exp(-2))):
        result = post("labs/distribution", {"case": case, "threshold": 1})
        assert isclose(result["analytic_probability"], expected) and result["wilson_width"] <= result["width_limit"]
        lower, upper = result["wilson_95"]
        badge = "模拟与理论相容" if lower <= expected <= upper else "差异待核对"
        assert result["badge"] == badge, case

    for group, flag in (("sampling", "replace"), ("alarm", "independent"),
                        ("interval", "variance_known"), ("test", "two_sided")):
        states = [post("tools/flipper", {"group": group, "params": {flag: value}}) for value in (False, True)]
        assert {state["active_index"] for state in states} == {0, 1}, group
        variants = [state["variants"][state["active_index"]] for state in states]
        assert variants[0]["formulas"] != variants[1]["formulas"] and variants[0]["metrics"] != variants[1]["metrics"], group
        assert all(variant["sources"] and all(ref["verified"] for ref in variant["sources"]) for variant in variants)

    conditions = {"goal": "test", "parameter": "mean", "design": "one", "normality": "yes",
                  "sigma_known": "no", "alpha": .05, "null_value": 6}
    compass = post("tools/compass", {k: v for k, v in conditions.items() if k != "null_value"})
    assert compass["status"] == "ready" and compass["method"]["id"] == "one_t" and len(compass["steps"]) == 5
    assert compass["references"] and all(ref["verified"] for ref in compass["references"])
    sample = [2, 4, 5, 6, 8, 10, 11, 13]
    csv = "value\n" + "\n".join(map(str, sample))
    analysis = post("tools/csv-check", conditions | {"csv": csv, "header": True})
    exact = ttest_1samp(sample, 6)
    assert isclose(analysis["inference"]["statistic"], exact.statistic)
    assert isclose(analysis["inference"]["p_value"], exact.pvalue)
    assert analysis["summaries"][0]["n"] == len(sample)
    assert client.post("/api/tools/csv-check", json=conditions | {"csv": "value\nNaN", "header": True}).status_code == 422
    print("PASS: quantile, four adjustable labs, two distribution runs, four condition flips, compass and valid/invalid CSV.")


def timed_smoke(client):
    quizzes = "/api/practice/quizzes"
    quiz = checked(client.post(quizzes, json={"count": 4}), 201)
    assert datetime.fromisoformat(quiz["deadline_at"]) - datetime.fromisoformat(quiz["started_at"]) == timedelta(minutes=15)
    assert len(quiz["questions"]) == 4 and quiz["results"] is None
    quiz_path = f"{quizzes}/{quiz['id']}"
    joint = Fraction(1, 4) * Fraction(4, 5)
    total = joint + Fraction(3, 4) * Fraction(1, 5)
    draft = {"screening": {"answers": {"joint": str(joint), "total": str(total), "posterior": str(joint / total)}, "confidence": .8}}
    checked(client.patch(quiz_path, json={"responses": draft}))
    assert checked(client.get(quiz_path))["responses"] == draft
    blank = {question["id"]: {"confidence": .8} for question in quiz["questions"] if question["id"] not in draft}
    scored = checked(client.post(f"{quiz_path}/submit", json={"responses": blank}))
    assert scored["status"] == "submitted" and scored["points"] == 5 and scored["max_points"] == 20

    exams = "/api/practice/exams"
    exam = checked(client.post(exams, json={"seed": 19}), 201)
    assert (exam["duration_minutes"], exam["max_points"], len(exam["questions"])) == (120, 70, 17)
    assert sum(question["max_points"] for question in exam["questions"]) == 70
    exam_path = f"{exams}/{exam['id']}"
    assert client.get(f"{exam_path}/export").status_code == 409
    first = exam["questions"][0]
    assert "3 颗为红球" in first["stem"] and "抽完放回" in first["stem"]
    probability = comb(2, 1) * Fraction(3, 8) * Fraction(5, 8)
    draft = {first["id"]: {"answers": {first["steps"][0]["id"]: str(probability)}, "confidence": .95}}
    checked(client.patch(exam_path, json={"responses": draft}))
    assert checked(client.get(exam_path))["responses"] == draft
    scored = checked(client.post(f"{exam_path}/submit"))
    assert (scored["status"], scored["points"], scored["max_points"], scored["seed"]) == ("submitted", 2, 70, 19)
    for dimension in ("chapter_losses", "cause_losses"):
        assert sum(row["lost"] for row in scored["results"][dimension]) == 68
    exported = client.get(f"{exam_path}/export")
    assert exported.status_code == 200 and "text/markdown" in exported.headers["content-type"] and "2 / 70" in exported.text
    assert checked(client.get("/api/calibration"))["count"] == 6
    print("PASS: 15-minute quiz 5/20, 120-minute exam 2/70, draft recovery, loss summaries, Markdown export.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Check serving HTML, verified pages and stateless calculations through Vite.")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        database = Path(directory) / "workbench.db"
        # The module also constructs the ASGI default app during import.
        with patch.dict("os.environ", {"HIT_DB_PATH": str(database)}):
            from backend.main import create_app
        with TestClient(create_app(db_path=database, config=None)) as client:
            assert checked(client.get("/api/runtime")) == {"model_available": False}
            pages = diagnosis_smoke(client)
            timed_smoke(client)
            if not args.base_url:
                page_smoke(client, pages)
                tools_smoke(client)
    if args.base_url:
        with httpx.Client(base_url=args.base_url, timeout=20) as client:
            response = client.get("/")
            assert response.status_code == 200 and "text/html" in response.headers["content-type"]
            assert checked(client.get("/api/health")) == {"status": "ok"}
            assert checked(client.get("/api/textbook/toc"))["page_count"] == 306
            assert isinstance(checked(client.get("/api/runtime"))["model_available"], bool)
            print(f"PASS: HTML, health, runtime and textbook directory through {args.base_url}.")
            page_smoke(client, pages)
            tools_smoke(client)


if __name__ == "__main__":
    main()
