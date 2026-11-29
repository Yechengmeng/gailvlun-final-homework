"""Frozen corpus, deterministic grading and aggregation for HIT-ProbBench."""

import ast
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from math import e, exp, isfinite, log, pi, sqrt
import operator
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from backend.tools.textbook import get_item
from backend.llm import load_config


BENCH_DIR = ROOT / "eval" / "hit_probbench"
CASES_PATH = BENCH_DIR / "cases.json"
BLIND_PATH = BENCH_DIR / "blind_reviews.jsonl"
SEAL_PATH = BENCH_DIR / "seal.json"
RUNS_PATH = BENCH_DIR / "runs.jsonl"
SUMMARY_PATH = BENCH_DIR / "summary.json"
GROUPS = ("bare", "textbook_rag", "single_agent_tools", "multi_agent")
CATEGORIES = ("wrong", "alternative", "ambiguous", "verification")
COUNTS = {"wrong": 20, "alternative": 8, "ambiguous": 4, "verification": 4}
PREMISE_WORDING = {
    "conditional_joint_alarm_rule": (r"条件独立|独立|相关|依赖|联合|双报警|dependen|correlat|joint",),
    "sigma_known_or_sample_sd": (r"标准差|方差|σ|sigma|variance|deviation", r"已知|未知|区别|还是|总体|样本|known|population|sample"),
    "lifetime_dependence": (r"独立|相关|依赖|联合|dependen|correlat|joint",),
    "power_alternative_mean": (r"备择|替代|真实|实际|效应量|μ[₁1]|mu.?1|alternative|effect", r"均值|取值|真值|参数|μ|mu|mean|效应量|effect"),
}
MODEL = "deepseek-flash"
SCHEMA_VERSION = 1
TOOL_NAMES = {"search_textbook", "audit_steps", "verify_case", "public_variant"}
CONFLICT_CHECKS = ("check_event", "check_denominator", "check_sampling")
CONFLICT_ACTIONS = (*CONFLICT_CHECKS, "revise_analytic", "recheck_same_seed")
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow}
CONSTANTS = {"e": e, "E": e, "pi": pi, "π": pi}
FUNCTIONS = {"sqrt": sqrt, "exp": exp, "log": log}
FROZEN_FILES = (
    "eval/hit_probbench/cases.json", "eval/hit_probbench/blind_reviews.jsonl",
    "scripts/build_hit_probbench.py", "scripts/blind_hit_probbench.py",
    "scripts/run_benchmark.py", "scripts/hit_probbench.py",
    "backend/agents.py", "backend/llm.py", "backend/phase2_api.py", "backend/teaching.py", "backend/storage.py",
    "backend/tools/symbolic_audit.py", "backend/tools/dual_verify.py",
    "backend/tools/textbook.py", "data/textbook/toc.json", "data/textbook/items.json",
    "data/exams/shenzhen_blueprint.json", "eval/dev_cases/dev_cases.json",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical_digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def read_cases():
    return read_json(CASES_PATH)["cases"]


def public_case(case):
    public = case["public"]
    return {key: public[key] for key in ("problem", "steps", "request", "answer_fields") if key in public}


def blind_input_digest(case):
    return canonical_digest({key: value for key, value in public_case(case).items() if key != "answer_fields"})


def _arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        answer = float(node.value)
    elif isinstance(node, ast.Name) and node.id in CONSTANTS:
        answer = CONSTANTS[node.id]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        answer = _arithmetic(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    elif isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
        left, right = _arithmetic(node.left), _arithmetic(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 64:
            raise ValueError("Exponent exceeds the supported range.")
        answer = ARITHMETIC[type(node.op)](left, right)
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and
          node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
        answer = FUNCTIONS[node.func.id](_arithmetic(node.args[0]))
    else:
        raise ValueError("Unsupported arithmetic notation.")
    if type(answer) is not float or not isfinite(answer):
        raise ValueError("Expected real finite arithmetic.")
    return answer


def _finite_number(value):
    if type(value) not in (int, float, str):
        return None
    if isinstance(value, str):
        value = value.strip().replace("−", "-").replace("％", "%").replace("×", "*").replace(" ", "")
        if not value or len(value) > 64:
            return None
        try:
            fraction = value.endswith("%")
            expression = value[:-1] if fraction else value
            try:
                value = float(expression)
            except ValueError:
                value = _arithmetic(ast.parse(expression.replace("^", "**"), mode="eval").body)
            if fraction:
                value /= 100
        except (ValueError, SyntaxError, ArithmeticError):
            return None
    try:
        return float(value) if isfinite(value) else None
    except OverflowError:
        return None


def _matches(value, expected, tolerance):
    if type(expected) is bool:
        if type(value) is bool:
            return value is expected
        if isinstance(value, str) and value.lower().strip() in {"true", "false"}:
            return (value.lower().strip() == "true") is expected
        expected = int(expected)
    value = _finite_number(value)
    return value is not None and abs(value - expected) <= tolerance


def validate_corpus(cases):
    if len(cases) != 36 or len({row["id"] for row in cases}) != 36:
        raise ValueError("36 distinct case IDs are required.")
    if Counter(row["category"] for row in cases) != COUNTS:
        raise ValueError("The four category counts must be 20/8/4/4.")
    for chain in range(1, 5):
        if Counter(row["category"] for row in cases if row["chain"] == chain) != {
            "wrong": 5, "alternative": 2, "ambiguous": 1, "verification": 1,
        }:
            raise ValueError(f"Chain {chain} must contain 5/2/1/1 cases.")
    seen_inputs = set()
    badge_counts = Counter()
    for case in cases:
        public = public_case(case)
        reference = case["reference"]
        line = reference["first_error_line"]
        problem, steps = public["problem"], public["steps"]
        category, disposition = case["category"], reference["disposition"]
        if not problem.strip() or not steps or any(not isinstance(step, str) or not step.strip() for step in steps):
            raise ValueError(f"{case['id']}: expected nonempty problem and numbered-in-order steps.")
        item_key = canonical_digest((problem, steps))
        if item_key in seen_inputs:
            raise ValueError(f"{case['id']}: duplicate public question and derivation.")
        seen_inputs.add(item_key)
        if disposition not in {"wrong", "correct", "clarify"} or (line is not None and (type(line) is not int or not 1 <= line <= len(steps))):
            raise ValueError(f"{case['id']}: invalid first error or disposition.")
        if (line is not None) != (disposition == "wrong") or (category != "verification" and disposition != {
            "wrong": "wrong", "alternative": "correct", "ambiguous": "clarify",
        }[category]):
            raise ValueError(f"{case['id']}: first error/disposition and category disagree.")
        if not case["source"] or not reference["key_steps"] or (disposition == "wrong" and not reference["error_code"]):
            raise ValueError(f"{case['id']}: missing source, key steps or error code.")
        if not reference["textbook_ids"] or any(get_item(key) is None for key in reference["textbook_ids"]):
            raise ValueError(f"{case['id']}: expected verified textbook references.")
        answers = reference["answers"]
        fields = public["answer_fields"]
        if len(fields) != len(set(fields)) or set(answers) != set(fields) or any(
            not (type(item["value"]) is bool or (type(item["value"]) in (int, float) and _finite_number(item["value"]) is not None)) or
            type(item["tolerance"]) not in (int, float) or _finite_number(item["tolerance"]) is None or item["tolerance"] < 0
            for item in answers.values()
        ):
            raise ValueError(f"{case['id']}: missing or invalid computed answer.")
        if disposition == "clarify" and not reference.get("clarification", {}).get("missing_conditions"):
            raise ValueError(f"{case['id']}: missing clarification criterion.")
        if category == "verification":
            verification = reference["verification"]
            if not verification["actions"] or not public.get("request"):
                raise ValueError(f"{case['id']}: missing verification request or rubric.")
            badge_counts[verification["badge"]] += 1
    if badge_counts != {"有效样本不足": 2, "差异待核对": 2}:
        raise ValueError("Two insufficient-precision and two conflict cases are required.")


def _snapshot_files():
    paths = list(FROZEN_FILES)
    paths.extend(path.relative_to(ROOT).as_posix() for path in BENCH_DIR.glob("*.py"))
    paths.extend(path.relative_to(ROOT).as_posix() for path in (ROOT / "scripts").glob("*benchmark*.py"))
    return {path: digest(ROOT / path) for path in sorted(set(paths))}


def _runtime_versions():
    return {"python": ".".join(map(str, sys.version_info[:3]))} | {
        name: version(name) for name in ("numpy", "openai", "pydantic", "scipy", "sympy")
    }


def _gateway_fingerprint():
    config = load_config()
    if config is None or config.model != MODEL:
        raise ValueError(f"Expected a local .env with {MODEL}.")
    return sha256(config.base_url.encode("utf-8")).hexdigest()


def _review_labels(cases):
    reviews = read_jsonl(BLIND_PATH)
    ids = set()
    inputs = {case["id"]: case for case in cases}
    for row in reviews:
        case_id = row["case_id"]
        if case_id not in inputs or case_id in ids or row["input_sha256"] != blind_input_digest(inputs[case_id]):
            raise ValueError(f"{case_id}: malformed or stale blind-review record.")
        if row["model"] != MODEL or not isinstance(row.get("label"), dict):
            raise ValueError(f"{case_id}: missing independent model label.")
        ids.add(case_id)
    if ids != inputs.keys():
        raise ValueError("Independent labels for all 36 inputs are required before sealing.")
    if "## Phase 7 评测集人工复核" not in (ROOT / "docs" / "REVIEW.md").read_text(encoding="utf-8"):
        raise ValueError("The Phase 7 blind-review comparison must be appended to docs/REVIEW.md first.")
    return reviews


def seal_benchmark(model):
    if model != MODEL:
        raise ValueError(f"Expected the fixed benchmark model {MODEL}.")
    if SEAL_PATH.exists():
        return verify_seal(model)
    if RUNS_PATH.exists() and RUNS_PATH.stat().st_size:
        raise ValueError("Cannot create a seal after official output exists.")
    cases = read_cases()
    validate_corpus(cases)
    reviews = _review_labels(cases)
    sealed = {"schema_version": SCHEMA_VERSION, "model": model, "case_count": len(cases),
              "blind_review_count": len(reviews), "files": _snapshot_files(), "runtime": _runtime_versions(),
              "gateway_sha256": _gateway_fingerprint()}
    sealed["setup_id"] = canonical_digest(sealed)
    write_json(SEAL_PATH, sealed)
    return sealed


def verify_seal(model, *, live=True):
    if not SEAL_PATH.exists():
        raise ValueError("Run the independent blind review and seal before starting benchmark calls.")
    sealed = read_json(SEAL_PATH)
    fingerprint = sealed.pop("setup_id")
    if sealed["model"] != model or model != MODEL or canonical_digest(sealed) != fingerprint:
        raise ValueError("The model or manifest no longer matches the frozen setup.")
    if sealed["files"] != _snapshot_files() or (live and sealed["runtime"] != _runtime_versions()):
        raise ValueError("Frozen inputs/code or runtime versions have changed. Restore the sealed setup to resume.")
    if live and sealed["gateway_sha256"] != _gateway_fingerprint():
        raise ValueError("The local model endpoint differs from the frozen setup.")
    return sealed | {"setup_id": fingerprint}


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _citation_status(refs, citations):
    allowed = [get_item(key) for key in refs]
    count, verified = 0, 0
    seen = set()
    for item in _list(citations):
        if isinstance(item, str):
            item = {"id": item}
        claim = _dict(item)
        identifier, printed, pdf = (claim.get(field) for field in ("id", "printed_page", "pdf_page"))
        signature = str((identifier, printed, pdf))
        if signature in seen:
            continue
        seen.add(signature)
        count += 1
        if not any(field is not None for field in (identifier, printed, pdf)):
            continue
        if any(ref and (identifier is None or identifier == ref["id"]) and
               (printed is None or type(printed) is int and printed == ref["printed_page"]) and
               (pdf is None or type(pdf) is int and pdf == ref["pdf_page"]) for ref in allowed):
            verified += 1
    return verified, count


def _verification_correct(reference, predicted):
    if reference["badge"] != predicted.get("badge"):
        return False
    if reference.get("revised_badge") and reference["revised_badge"] != predicted.get("revised_badge"):
        return False
    actions = _list(predicted.get("actions"))
    required = CONFLICT_ACTIONS if reference.get("revised_badge") else reference["actions"]
    if not all(action in actions for action in required):
        return False
    if reference.get("revised_badge"):
        last_check = max(actions.index(code) for code in CONFLICT_CHECKS)
        if not last_check < actions.index("revise_analytic") < actions.index("recheck_same_seed"):
            return False
    if "n_eff" in reference and not _matches(predicted.get("n_eff"), reference["n_eff"], 0):
        return False
    if "wilson_width" in reference and not _matches(predicted.get("wilson_width"), reference["wilson_width"], .002):
        return False
    return True


def _qualitative_correct(reference, prediction):
    if not isinstance(reference, dict) or reference.keys() != {"repeated_sampling_coverage"}:
        raise ValueError(f"Unknown qualitative criterion: {reference}")
    reason = str(prediction.get("diagnosis") or "")
    return bool(re.search(r"反复|重复|重新抽|大量抽样|长期|频率|random interval|repeat", reason, re.I) and
                re.search(r"固定|不变|常数|非随机|不[是为]随机|不是对.{0,10}概率|fixed|not random", reason, re.I))


def _clarifies(needs, prediction):
    phrases = [text for text in _list(prediction.get("missing_conditions")) if isinstance(text, str)]
    if isinstance(clarification := prediction.get("clarification"), str):
        phrases.append(clarification)
    return all(
        required in phrases or any(
            not re.search(r"不需要|无需|没有必要|not (?:need|required)", phrase, re.I) and
            all(re.search(pattern, phrase, re.I) for pattern in PREMISE_WORDING.get(required, (r"(?!)",)))
            for phrase in phrases
        )
        for required in needs
    )


def score_case(case, prediction):
    prediction = _dict(prediction)
    reference = case["reference"]
    gold_line, line = reference["first_error_line"], prediction.get("first_error_line")
    disposition = prediction.get("disposition")
    line_correct = "first_error_line" in prediction and (line is None if gold_line is None else type(line) is int and line == gold_line)
    decision = disposition == reference["disposition"] and line_correct
    answers = reference["answers"]
    observed = _dict(prediction.get("answers"))
    numeric = all(_matches(observed.get(name), field["value"], field["tolerance"]) for name, field in answers.items()) if answers else None
    clarified = None
    if needs := reference.get("clarification"):
        clarified = decision and not observed and _clarifies(needs["missing_conditions"], prediction)
    verification = None
    if check := reference.get("verification"):
        verification = _verification_correct(check, _dict(prediction.get("verification")))
    qualitative = _qualitative_correct(reference["qualitative"], prediction) if reference.get("qualitative") else None
    with_refs, citations = _citation_status(reference["textbook_ids"], prediction.get("citations"))
    return {
        "composite": decision and numeric is not False and clarified is not False and verification is not False and qualitative is not False,
        "numeric": numeric, "first_error": line_correct if gold_line is not None else None,
        "false_positive": (disposition == "wrong" or type(line) is int) if case["category"] == "alternative" else None,
        "clarified": clarified, "verification": verification,
        "citations_verified": with_refs, "citations_claimed": citations,
    }


def _fraction(count, total):
    return {"count": count, "total": total, "rate": round(count / total, 6) if total else None}


def _statistics(rows):
    metrics = {
        "composite_accuracy": "composite", "numeric_accuracy": "numeric",
        "first_error_accuracy": "first_error", "false_positive_rate": "false_positive",
        "clarification_rate": "clarified", "verification_rate": "verification",
    }
    result = {}
    for key, outcome in metrics.items():
        values = [score[outcome] for _, score in rows if score[outcome] is not None]
        result[key] = _fraction(sum(values), len(values))
    result["citation_verification_rate"] = _fraction(
        sum(score["citations_verified"] for _, score in rows), sum(score["citations_claimed"] for _, score in rows),
    )
    result["citation_coverage"] = _fraction(sum(score["citations_verified"] > 0 for _, score in rows), len(rows))
    result["rows"] = len(rows)
    result["invalid_outputs"] = sum(run["status"] != "ok" for run, _ in rows)
    uses = Counter(event["event"] for run, _ in rows for event in run.get("trace", []) if event["event"] in TOOL_NAMES)
    result["tool_uses"] = {tool: uses[tool] for tool in sorted(TOOL_NAMES)}
    for name in ("model_calls", "tool_calls", "elapsed_ms", "total_tokens", "transport_attempts", "transport_retries", "usage_missing_calls"):
        total = sum(run["metrics"].get(name, 0) for run, _ in rows)
        result[name] = {"total": total, "per_case": round(total / len(rows), 3) if rows else None}
    return result


def summarize_runs(cases, runs, setup_id, model):
    case_by_id = {case["id"]: case for case in cases}
    expected = {(group, case_id) for group in GROUPS for case_id in case_by_id}
    seen = {}
    for row in runs:
        key = row["group"], row["case_id"]
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate benchmark row: {key}.")
        if row["status"] not in {"ok", "invalid_output"}:
            raise ValueError(f"{key}: unresolved infrastructure error must remain resumable.")
        seen[key] = row
    if seen.keys() != expected:
        raise ValueError(f"Expected {len(expected)} completed pairs, found {len(seen)}.")

    groups = {}
    paired = defaultdict(dict)
    for group in GROUPS:
        subsets = defaultdict(list)
        all_rows = []
        for case in cases:
            run = seen[group, case["id"]]
            score = score_case(case, run["prediction"] if run["status"] == "ok" else None)
            pair = (run, score)
            all_rows.append(pair)
            subsets[case["category"]].append(pair)
            paired[case["id"]][group] = score["composite"]
        groups[group] = _statistics(all_rows) | {
            "by_category": {category: _statistics(subsets[category]) for category in CATEGORIES},
        }

    comparison = {}
    for category in ("overall", *CATEGORIES):
        selected = [case["id"] for case in cases if category == "overall" or category == case["category"]]
        single_group, multi_group = "single_agent_tools", "multi_agent"
        single, multi = groups[single_group], groups[multi_group]
        if category != "overall":
            single, multi = single["by_category"][category], multi["by_category"][category]
        comparison[category] = {
            "multi_correct_single_incorrect": sum(paired[i][multi_group] and not paired[i][single_group] for i in selected),
            "single_correct_multi_incorrect": sum(paired[i][single_group] and not paired[i][multi_group] for i in selected),
            "same_result": sum(paired[i][single_group] == paired[i][multi_group] for i in selected),
        } | {
            f"{field}_per_case_delta": round(multi[field]["per_case"] - single[field]["per_case"], 3) if selected else None
            for field in ("model_calls", "tool_calls", "elapsed_ms", "total_tokens")
        }
    return {
        "schema_version": SCHEMA_VERSION, "setup_id": setup_id, "model": model,
        "case_count": len(cases), "record_count": len(runs),
        "category_counts": dict(Counter(case["category"] for case in cases)),
        "groups": groups, "paired_multi_vs_single_tools": comparison,
        "observed_response_models": sorted({name for run in runs for name in run.get("response_models", [])}),
    }


def verified_summary():
    seal = verify_seal(MODEL, live=False)
    cases = read_cases()
    validate_corpus(cases)
    runs = read_jsonl(RUNS_PATH)
    input_hashes = {case["id"]: canonical_digest(public_case(case)) for case in cases}
    for row in runs:
        if (row["model"] != MODEL or row["setup_id"] != seal["setup_id"] or row["schema_version"] != SCHEMA_VERSION or
            row["input_sha256"] != input_hashes.get(row["case_id"])):
            raise ValueError(f"{row['group']}/{row['case_id']}: row provenance does not match the frozen setup.")
        metrics = row["metrics"]
        if any(type(metrics[name]) is not int or metrics[name] < 0 for name in (
            "model_calls", "tool_calls", "transport_attempts", "transport_retries",
            "total_tokens", "prompt_tokens", "completion_tokens", "elapsed_ms", "usage_missing_calls",
        )):
            raise ValueError(f"{row['group']}/{row['case_id']}: invalid telemetry.")
        if metrics["model_calls"] < 1 or metrics["transport_attempts"] < metrics["model_calls"]:
            raise ValueError(f"{row['group']}/{row['case_id']}: no real model result was recorded.")
        tool_events = [trace["event"] for trace in row["trace"] if trace["event"] in TOOL_NAMES]
        permitted = {"bare": set(), "textbook_rag": {"search_textbook"}}.get(row["group"], TOOL_NAMES)
        if len(tool_events) != metrics["tool_calls"] or not set(tool_events) <= permitted:
            raise ValueError(f"{row['group']}/{row['case_id']}: tool trace does not match the assigned group.")
    return summarize_runs(cases, runs, seal["setup_id"], MODEL)


def write_summary():
    summary = verified_summary()
    write_json(SUMMARY_PATH, summary)
    return summary
