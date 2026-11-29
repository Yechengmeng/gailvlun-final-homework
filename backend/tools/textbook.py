"""Search the locally verified HIT textbook index."""

import json
import re
from pathlib import Path
from unicodedata import normalize


TEXTBOOK_DATA = Path(__file__).resolve().parents[2] / "data" / "textbook"
ERROR_REFERENCES = {
    "conditional_direction": ("definition-2.1.1", "theorem-2.3.1", "example-2.3.2"),
    "event_independence": ("definition-2.4.1", "section-2.4", "definition-2.1.1"),
    "expectation_factorization": ("5.1", "5.3"),
    "variance_additivity": ("5.2", "5.3"),
    "unknown_variance_z": ("mean-ci-unknown-variance", "mean-ci-known-variance", "theorem-6.4.3"),
    "sample_variance_n": ("definition-6.4.2", "theorem-6.4.2"),
    "wrong_degrees_of_freedom": ("theorem-6.4.3", "theorem-6.4.2", "definition-6.3.2"),
    "sampling_binomial": ("distribution-hypergeometric", "distribution-binomial"),
    "inverse_jacobian": ("transform-square", "transform-one-variable"),
    "transform_branches": ("transform-square", "transform-one-variable"),
    "extrema_event": ("extrema-independent", "definition-2.4.1"),
    "test_critical_tail": ("mean-test-z", "mean-test-t", "test-p-value"),
    "test_error_type": ("test-errors", "mean-test-z"),
    "p_value_definition": ("test-p-value", "mean-test-z"),
}
DISAMBIGUATION = {
    "conditional_direction": (("definition-2.1.1", "theorem-2.2.1"),
        "你卡在条件概率的分母该选哪个事件，还是卡在怎样算出这个事件的总概率？"),
    "event_independence": (("definition-2.4.1", "definition-2.1.1"),
        "你卡在如何判断两个事件独立，还是卡在第二次检测应该在哪个条件下计算？"),
    "unknown_variance_z": (("corollary-6.4.1", "theorem-6.4.3"),
        "你卡在怎样区分已知总体方差与样本方差，还是卡在方差未知时怎样选分布？"),
    "wrong_degrees_of_freedom": (("definition-6.4.2", "definition-6.3.2"),
        "你卡在样本方差的分母怎样确定，还是卡在 t 分布该用哪个自由度？"),
}
SEARCH_PHRASES = (
    "条件概率", "乘法定理", "全概率", "贝叶斯", "独立性", "相互独立", "检测阳性", "患病概率",
    "数学期望", "协方差", "样本均值", "样本方差", "方差已知", "方差未知", "自由度", "t分布",
    "置信区间", "区间估计", "抽样分布", "正态总体",
    "超几何", "二项分布", "无放回", "指数分布", "无记忆性", "随机变量函数", "卷积", "最大值", "最小值",
    "假设检验", "两类错误", "拒绝域", "功效", "p值",
)


def _toc_entries(nodes):
    for node in nodes:
        if node.get("verified") is True:
            yield {key: value for key, value in node.items() if key != "children"}
        yield from _toc_entries(node.get("children", []))


def _verified_index():
    with (TEXTBOOK_DATA / "toc.json").open(encoding="utf-8") as toc_file:
        toc = json.load(toc_file)
    with (TEXTBOOK_DATA / "items.json").open(encoding="utf-8") as item_file:
        items = json.load(item_file)["items"]
    index = {row["id"]: row for row in _toc_entries(toc["chapters"] + toc["back_matter"])}
    index.update({row["id"]: row for row in items if row.get("verified") is True})
    for row in index.values():
        if "prerequisite_ids" in row:
            row["prerequisite_ids"] = [key for key in row["prerequisite_ids"] if key in index]
    return index


def get_item(item_id: str) -> dict | None:
    """Return a verified textbook item or table-of-contents record by ID."""
    return _verified_index().get(item_id)


def _normalized(text):
    return re.sub(r"\s+", "", normalize("NFKC", text).lower())


def _score(query, number_queries, phrases, row):
    if not query:
        return int("chain" in row)
    title = _normalized(row["title"])
    number = _normalized(row.get("number", ""))
    identifier = _normalized(row["id"])
    if query in (title, number, identifier):
        return 100
    if any(re.search(rf"(?<![\d.]){re.escape(value)}(?![\d.])", number) for value in number_queries):
        return 85
    if query in title or (len(title) >= 3 and title in query):
        return 60
    if len(query) >= 2 and query in _normalized(" ".join(row.get("conditions", []))):
        return 25
    return 15 * sum(phrase in title for phrase in phrases)


def search_textbook(query: str = "", error_code: str | None = None,
                    chain: int | None = None, limit: int = 5) -> dict:
    """Rank checked references and return checked prerequisites as separate records."""
    index = _verified_index()
    query = _normalized(query)
    numbers = re.findall(r"(?<![\d.])\d+(?:\.\d+)+(?![\d.])", query)
    phrases = [phrase for phrase in SEARCH_PHRASES if phrase in query]
    preferred = ERROR_REFERENCES.get(error_code, ())
    preferred_scores = {key: 200 - position for position, key in enumerate(preferred)}
    scored = []
    for key, row in index.items():
        if chain is not None and row.get("chain") != chain and key not in preferred_scores:
            continue
        if chain is not None and row.get("chain", chain) != chain:
            continue
        score = preferred_scores.get(key) or _score(query, numbers, phrases, row)
        if score and (query or not preferred or key in preferred_scores):
            scored.append((score, "chain" in row, row))
    scored.sort(key=lambda match: match[:2], reverse=True)
    matches = [row for _, _, row in scored[:max(0, limit)]]

    ambiguous_ids, question = DISAMBIGUATION.get(error_code, ((), None))
    ambiguities = [index[key] for key in ambiguous_ids if key in index] if matches else []
    if len(ambiguities) < 2:
        ambiguities, question = [], None
    match_ids = {row["id"] for row in matches}
    prerequisite_ids = dict.fromkeys(
        key for row in matches for key in row.get("prerequisite_ids", []) if key not in match_ids
    )
    for row in ambiguities:
        if row["id"] not in match_ids:
            prerequisite_ids[row["id"]] = None
    return {
        "matches": matches,
        "prerequisites": [index[key] for key in prerequisite_ids],
        "ambiguities": ambiguities,
        "disambiguation_question": question,
    }
