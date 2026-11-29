"""Independently label the public HIT-ProbBench inputs and prepare human review."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
import sys
from time import sleep

from openai import APIConnectionError, APIStatusError

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from backend.agents import decode_object, redact
from backend.llm import load_config, make_client, safe_error
from scripts.hit_probbench import (
    BLIND_PATH, MODEL, blind_input_digest, public_case, read_cases, read_jsonl, seal_benchmark, validate_corpus,
)


REVIEW_DOC = ROOT / "docs" / "REVIEW.md"
HEADING = "## Phase 7 评测集人工复核"
SAMPLE_SEED = 726036
PROMPT = """
你是独立复核员。只依据各题的公开题干和按顺序编号的学生步骤，不参考任何现成答案。
对每题找最早能确认的错步。首行从 1 数起。正确但写法不同的解法判为 correct。
必要前提不明确且不能推出时选 clarify，first_error_line 为 null，指出缺少什么。
若数学推导本身有确定首错选 wrong。模拟结果与解析结果的统计核查另给 verification_badge。
如果题目要求模拟核查，按 Wilson 95% 区间全宽 ≤ 0.04 判断精度。
精度不足用“有效样本不足”，达标后比较该题待核查理论值和区间，选“差异待核对”或“模拟与理论相容”。
无模拟核查要求时 verification_badge 为 null。
只输出一个 JSON 对象，labels 是数组。每个输入 id 恰好一次，使用以下字段。
{"labels":[{"id":"输入编号","disposition":"wrong|correct|clarify","first_error_line":null,
"verification_badge":null,"reason":"一句话说明首错、所缺前提或为何成立"}]}
""".strip()


def _payload(case, opaque_id):
    public = public_case(case)
    return {"id": opaque_id, "problem": public["problem"],
            "steps": [{"line": number, "text": text} for number, text in enumerate(public["steps"], 1)]} | (
        {"simulation": public["request"]} if "request" in public else {}
    )


def _decoded_batch(content, cases):
    labels = decode_object(content).get("labels")
    if not isinstance(labels, list) or len(labels) != len(cases):
        return None
    inputs = {f"q{number}": case for number, case in enumerate(cases, 1)}
    results = {}
    for row in labels:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            return None
        case = inputs.get(row["id"])
        if case is None or case["id"] in results:
            return None
        disposition = row.get("disposition")
        line = row.get("first_error_line")
        badge = row.get("verification_badge")
        reason = row.get("reason")
        if (disposition not in ("wrong", "correct", "clarify") or "first_error_line" not in row or
            (line is not None and (type(line) is not int or not 1 <= line <= len(public_case(case)["steps"]))) or
            (line is not None) != (disposition == "wrong") or
            badge not in (None, "有效样本不足", "差异待核对", "模拟与理论相容") or
            not isinstance(reason, str) or not reason.strip()):
            return None
        results[case["id"]] = {"disposition": disposition, "first_error_line": line,
                               "verification_badge": badge, "reason": reason.strip()[:360]}
    return results


def _label_batch(cases, config):
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": json.dumps([_payload(case, f"q{number}") for number, case in enumerate(cases, 1)],
                                               ensure_ascii=False)},
    ]
    ok = False
    with make_client(config, timeout=80) as client:
        for attempt in range(4):
            try:
                response = client.chat.completions.create(model=config.model, messages=messages, max_tokens=4096)
                result = _decoded_batch(response.choices[0].message.content, cases) if response.choices else None
                if result is not None:
                    ok = True
                    break
            except (APIConnectionError, APIStatusError) as error:
                if isinstance(error, APIStatusError) and error.status_code not in {408, 409, 429} and error.status_code < 500:
                    raise RuntimeError(safe_error(error, config)) from None
            if attempt < 3:
                sleep(1.5 * 2**attempt)
    if not ok:
        if len(cases) > 1:
            # A malformed batch must not erase valid independent coverage. Retry as smaller blind inputs.
            middle = len(cases) // 2
            return _label_batch(cases[:middle], config) + _label_batch(cases[middle:], config)
        raise RuntimeError(f"Independent reviewer did not return a usable label for {cases[0]['id']}.")
    return [{
        "case_id": case["id"], "model": config.model,
        "input_sha256": blind_input_digest(case), "label": redact(result[case["id"]], config),
    } for case in cases]


def _verdict(row):
    name = {"wrong": f"第 {row.get('first_error_line')} 行首错", "correct": "推导无确定错步", "clarify": "条件不足，先澄清"}
    badge = row.get("verification_badge")
    return name[row["disposition"]] + (f"，{badge}" if badge else "")


def _cell(value):
    return " ".join(value.replace("|", "｜").split())


def review_markdown(cases, reviews):
    blind = {row["case_id"]: row["label"] for row in reviews}
    by_id = {row["id"]: row for row in cases}
    disagreement = {}
    for case in cases:
        gold = case["reference"]
        first = {"disposition": gold["disposition"], "first_error_line": gold["first_error_line"],
                 "verification_badge": gold.get("verification", {}).get("badge")}
        second = blind[case["id"]]
        if any(second[key] != value for key, value in first.items()):
            disagreement[case["id"]] = (first, second)
    sample = Random(SAMPLE_SEED).sample(sorted(blind), round(len(cases) * .2))
    selection = sorted(set(disagreement) | set(sample))
    lines = [
        HEADING, "",
        "以下题目来自 [HIT-ProbBench 题集](../eval/hit_probbench/cases.json)。请按编号查看公开题干和学生步骤。"
        "第二轮模型只收到题干和步骤，以及题面所需的模拟设置。", "",
        f"已独立复标 {len(reviews)} 题。找到 {len(disagreement)} 题有分歧。用固定种子 {SAMPLE_SEED} "
        f"从全体随机抽查 {len(sample)} 题，合并后共 {len(selection)} 个待审编号。", "",
        "正式运行按封存时的代码标注计分。请确认首错与教学前提。数值答案已由代码生成。", "",
        "| 编号 | 入选原因 | A 封存标注及依据 | B 独立复标 | 请核对 |",
        "|---|---|---|---|---|",
    ]
    for case_id in selection:
        case = by_id[case_id]
        gold = case["reference"]
        label = blind[case_id]
        gold_status = _verdict(gold | {"verification_badge": gold.get("verification", {}).get("badge")})
        source_reason = "。".join(step.rstrip("。") for step in gold["key_steps"][:3]) + "。"
        mode = "分歧与抽查" if case_id in disagreement and case_id in sample else "独立复标分歧" if case_id in disagreement else "20% 随机抽查"
        ask = "选 A 或 B" if case_id in disagreement else "A 同意当前标注。B 指出需改的行号、前提或核查结论。"
        lines.append(f"| `{case_id}` | {mode} | {_cell(gold_status + '。' + source_reason)} | "
                     f"{_cell(_verdict(label) + '。' + label['reason'])} | {ask} |")
    lines.append("")
    return "\n".join(lines), len(disagreement), sample, len(selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Seal the finalized fixture and scripts after review.")
    args = parser.parse_args()
    config = load_config()
    if config is None or config.model != MODEL:
        parser.error(f"The workspace .env must have the benchmark model {MODEL}.")
    cases = read_cases()
    validate_corpus(cases)
    existing = read_jsonl(BLIND_PATH) if BLIND_PATH.exists() else []
    by_id = {case["id"]: case for case in cases}
    for review in existing:
        case_id = review["case_id"]
        if case_id not in by_id or review["model"] != MODEL or review["input_sha256"] != blind_input_digest(by_id[case_id]):
            parser.error("Existing blind review belongs to another corpus. Preserve it before starting a different review.")
    if len(existing) != len({row["case_id"] for row in existing}):
        parser.error("Existing blind review contains duplicate IDs.")
    seen = {row["case_id"] for row in existing}
    remaining = [case for case in cases if case["id"] not in seen]
    batches = [remaining[index:index + 4] for index in range(0, len(remaining), 4)]
    if batches:
        with ThreadPoolExecutor(max_workers=5) as pool, BLIND_PATH.open("a", encoding="utf-8") as journal:
            for reviews in pool.map(lambda batch: _label_batch(batch, config), batches):
                for row in reviews:
                    journal.write(json.dumps(row, ensure_ascii=False) + "\n")
                journal.flush()
                existing.extend(reviews)
                print(f"Independent review: {len(existing)}/{len(cases)}", flush=True)
    review_doc = REVIEW_DOC.read_text(encoding="utf-8")
    review_text, differences, sample, selected = review_markdown(cases, existing)
    if HEADING not in review_doc:
        with REVIEW_DOC.open("a", encoding="utf-8") as stream:
            stream.write("\n" + review_text)
    elif review_text.strip() not in review_doc:
        parser.error("The existing Phase 7 review section does not match the independently labeled corpus.")
    print(f"Independent review: {len(existing)} labels, {differences} disagreements, {len(sample)} random, {selected} unique.")
    if args.seal:
        print(f"Sealed comparison setup {seal_benchmark(config.model)['setup_id']}.")


if __name__ == "__main__":
    raise SystemExit(main())
