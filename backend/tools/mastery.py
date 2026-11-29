"""Compute mastery, confidence calibration, and review priorities."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta

from scipy.stats import beta as beta_distribution


CONFIDENCE_LEVELS = (0.6, 0.8, 0.95)
HIGH_CONFIDENCE = 0.95
REVIEW_INTERVALS = (1, 3, 7, 14)
RECENT_DAYS = 14


def is_high_confidence_wrong(correct: bool | None, confidence: float | None) -> bool:
    return correct is False and confidence is not None and confidence >= HIGH_CONFIDENCE


def summarize_mastery(knowledge_id: str, alpha: int = 1, beta: int = 1) -> dict:
    return {
        "knowledge_id": knowledge_id,
        "alpha": alpha,
        "beta": beta,
        "count": alpha + beta - 2,
        "mean": alpha / (alpha + beta),
        "ci95": beta_distribution.ppf((0.025, 0.975), alpha, beta).tolist(),
    }


def summarize_calibration(attempts: list[dict]) -> dict:
    scored = [item for item in attempts if item["independent"] and item["confidence"] is not None]
    by_level = {level: [] for level in CONFIDENCE_LEVELS}
    for item in scored:
        # The learner sees three choices. Group any other valid input by the nearest choice.
        level = min(CONFIDENCE_LEVELS, key=lambda level: abs(level - item["confidence"]))
        by_level[level].append(item["correct"])
    return {
        "count": len(scored),
        "brier_score": (
            sum((item["confidence"] - item["correct"]) ** 2 for item in scored) / len(scored)
            if scored else None
        ),
        "bins": [
            {"confidence": level, "count": len(values), "actual": sum(values) / len(values) if values else None}
            for level, values in by_level.items()
        ],
        "high_confidence_wrong_count": sum(item["high_confidence_wrong"] for item in scored),
    }


def _cause_codes(wrong_causes: list) -> set[str]:
    codes = set()
    for cause in wrong_causes:
        code = (cause.get("code") or cause.get("id")) if isinstance(cause, dict) else cause
        if isinstance(code, str) and code:
            codes.add(code)
    return codes


def build_review_queue(attempts: list[dict], now: datetime) -> list[dict]:
    by_knowledge = defaultdict(list)
    for item in attempts:
        if item["independent"]:
            by_knowledge[item["knowledge_id"]].append(item)

    cutoff = now - timedelta(days=RECENT_DAYS)
    queue = []
    for knowledge_id, items in by_knowledge.items():
        streak = 0
        causes = Counter()
        high_confidence_wrong = False
        for item in items:
            streak = streak + 1 if item["correct"] else 0
            if not item["correct"] and datetime.fromisoformat(item["created_at"]) >= cutoff:
                causes.update(_cause_codes(item["wrong_causes"]))
                high_confidence_wrong |= item["high_confidence_wrong"]

        interval = REVIEW_INTERVALS[min(max(0, streak - 1), len(REVIEW_INTERVALS) - 1)]
        due_at = datetime.fromisoformat(items[-1]["created_at"]) + timedelta(days=interval)
        queue.append({
            "knowledge_id": knowledge_id,
            "due_at": due_at.isoformat(timespec="microseconds"),
            "interval_days": interval,
            "streak": streak,
            "recent_same_miss_count": max((count for count in causes.values() if count > 1), default=0),
            "high_confidence_wrong": high_confidence_wrong,
            "wrong_causes": sorted(causes, key=lambda cause: (-causes[cause], cause)),
        })

    # A due-day tie lets repeated error causes and overconfidence affect the order.
    return sorted(queue, key=lambda item: (
        item["due_at"][:10], -item["recent_same_miss_count"], -item["high_confidence_wrong"],
        item["due_at"], item["knowledge_id"],
    ))
