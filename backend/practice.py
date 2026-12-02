"""Timed microquizzes with local, deterministic rubric scoring."""

from datetime import datetime
import re
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from scipy.stats import norm, t
from sympy import Rational, binomial, sqrt

from backend.exam_timer import (
    ASSESSMENT_LOCK, DEFAULT_MINUTES, UNTIMED_MINUTES, abort_assessment, access_timed_assessment, annotate_timers, change_timer,
    initialize_assessment_timers, protect_deadlines, register_timer, reject_paused_draft,
)
from backend.storage import ActiveAssessmentError, Store
from backend.tools.dual_verify import sampling_probability
from backend.tools.textbook import get_item


QUIZ_MINUTES = DEFAULT_MINUTES["quiz"]
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:/[0-9]+)?%?\Z")
NUMBER_TOLERANCE = Rational("0.000001")


def _step(step_id, prompt, points, expected, reference_id, explanation, *, choices=None, misconception=None):
    return {
        "id": step_id,
        "prompt": prompt,
        "points": points,
        "expected": str(expected),
        "reference_id": reference_id,
        "explanation": explanation,
        **({"misconception": misconception} if misconception else {}),
        **({"choices": [{"value": value, "label": label} for value, label in choices]} if choices else {}),
    }


def _question(question_id, title, stem, knowledge_id, *steps):
    return {"id": question_id, "title": title, "stem": stem, "knowledge_id": knowledge_id,
            "max_points": sum(step["points"] for step in steps), "steps": list(steps),
            "human_review": question_id in {"screening", "mean-unknown"}}


def _question_bank():
    joint = Rational(1, 4) * Rational(4, 5)
    total = joint + Rational(3, 4) * Rational(1, 5)
    alarm_joint = Rational(1, 5) * Rational(3, 4)
    alarm_total = alarm_joint + Rational(4, 5) * Rational(1, 4)
    measurements = [Rational(value) for value in (2, 4, 6)]
    mean = sum(measurements) / len(measurements)
    squared_deviations = sum((value - mean) ** 2 for value in measurements)
    denominator = len(measurements) - 1
    z_given = f"{norm.isf(.025):.2f}"
    t_given = f"{t.isf(.025, 3):.3f}"
    distribution_choices = (("z", "标准正态分布"), ("t", "t 分布"), ("chi2", "χ² 分布"))
    unknown_margin = Rational(t_given) * 2 / sqrt(4)
    known_margin = Rational(z_given) * 2 / sqrt(4)
    sampling_models = (("hypergeom", "超几何分布"), ("binomial", "二项分布"))
    cdf_two = f"{norm.cdf(2):.4f}"
    p_two = 2 * (1 - Rational(cdf_two))
    decisions = (("reject", "拒绝 H₀"), ("retain", "不拒绝 H₀"))

    return (
        _question("screening", "筛查与条件方向",
                  "一批零件中有 1/4 的零件存在缺陷。有缺陷时报警的概率为 4/5，无缺陷时报警的概率为 1/5。"
                  "随机抽取一件零件，记 D 为有缺陷，A 为报警。求联合概率、报警概率和报警后的缺陷概率。",
                  "definition-2.1.1",
                  _step("joint", "求 P(D∩A)", 1, joint, "definition-2.1.1",
                        "以缺陷状态为条件，联合概率为缺陷率乘以有缺陷时的报警率。"),
                  _step("total", "求 P(A)", 2, total, "theorem-2.2.1",
                        "报警来自有缺陷和无缺陷两种互斥来源，将两项联合概率相加。"),
                  _step("posterior", "求 P(D|A)", 2, joint / total, "theorem-2.3.1",
                        "既然已知发生报警，分母就是 P(A)。",
                        misconception=("conditional_direction", ("4/5",)))),
        _question("sample-variance", "三次测量的样本方差",
                  "某次实验的三个独立观测值为 2、4、6。总体均值未知。按教材定义求样本均值、"
                  "关于样本均值的离差平方和、样本方差的分母和样本方差。",
                  "definition-6.4.2",
                  _step("mean", "求样本均值", 1, mean, "definition-6.4.2",
                        "样本均值是三个观测值的算术平均。"),
                  _step("squares", "求离差平方和", 1, squared_deviations, "definition-6.4.2",
                        "分别把三个观测值减去样本均值，平方后相加。"),
                  _step("denominator", "写出分母的数值", 1, denominator, "definition-6.4.2",
                        "离差以样本均值为中心，按教材定义分母为 n−1。",
                        misconception=("sample_variance_n", (str(len(measurements)),))),
                  _step("variance", "求样本方差", 2, squared_deviations / denominator, "definition-6.4.2",
                        "离差平方和除以 n−1。")),
        _question("sampling-model", "两件抽检的分布选型",
                  "某箱有 12 件产品，其中 6 件为次品。随机不放回抽 2 件，求两件均为次品的概率。写出次品数的分布和有利的无序取法数。",
                  "distribution-hypergeometric",
                  _step("model", "选择抽到的次品数的分布", 1, "hypergeom", "distribution-hypergeometric",
                        "抽取后不放回，使下次抽中的条件概率随已取样品而变。", choices=sampling_models,
                        misconception=("sampling_binomial", ("binomial",))),
                  _step("favorable", "求两个次品的无序取法数", 2, binomial(6, 2), "distribution-hypergeometric",
                        "从 6 件次品中任取 2 件。"),
                  _step("probability", "求两件都是次品的概率", 2, sampling_probability(12, 6, 2, 2, False), "distribution-hypergeometric",
                        "有利组合数除以从 12 件产品取 2 件的总组合数。")),
        _question("normal-test", "双侧均值检验",
                  f"总体为正态且总体标准差已知。检验 H₀: μ=0 与 H₁: μ≠0，α=0.05，已算得 Z=2。给定 z₀.₀₂₅={norm.isf(.025):.3f}、z₀.₀₅={norm.isf(.05):.3f}、Φ(2)={cdf_two}。给出正临界值、双侧 p 值及结论。",
                  "mean-test-z",
                  _step("critical", "填写正临界值", 1, Rational(f"{norm.isf(.025):.3f}"), "mean-test-z",
                        "双侧检验每尾用 α/2。", misconception=("test_critical_tail", (f"{norm.isf(.05):.3f}",))),
                  _step("pvalue", "求双侧 p 值", 2, p_two, "test-p-value",
                        "在 H₀ 下计算 Z≥2 的上尾概率，并乘 2。", misconception=("test_critical_tail", (str(p_two/2),))),
                  _step("decision", "给出检验结论", 2, "reject" if p_two < Rational(1, 20) else "retain", "mean-test-z",
                        "将双侧 p 值与显著性水平比较。", choices=decisions)),
        _question("reused-alarm", "重复报警与独立性",
                  "一批产品中有 1/5 是次品。第一次检测在次品和合格品下报警的概率分别是 3/4 和 1/4。"
                  "第二块屏幕原样显示第一次的结果。记两块屏幕的报警为 A₁、A₂。已知两块屏幕都报警，求次品概率。",
                  "definition-2.4.1",
                  _step("intersection", "A₁∩A₂ 是哪个事件？", 1, "first", "definition-2.4.1",
                        "两块屏幕显示同一结果，交集等于第一次报警。",
                        choices=(("first", "A₁"), ("empty", "空事件"), ("new", "比 A₁ 更小的事件"))),
                  _step("product", "给定产品状态后，能否直接相乘两次报警的条件概率？", 2, "no", "definition-2.4.1",
                        "相乘要求给定状态后两次报警条件独立，此题的两次显示共享同一结果。",
                        choices=(("yes", "能"), ("no", "不能")), misconception=("event_independence", ("yes",))),
                  _step("posterior", "求两块屏幕均报警时的次品概率", 2, alarm_joint / alarm_total,
                        "theorem-2.3.1", "将条件事件化简为 A₁，再使用贝叶斯公式。")),
        _question("mean-unknown", "总体方差未知的均值区间",
                  f"从单个正态总体抽取 4 个独立观测。样本均值为 10，样本标准差为 2，总体方差未知。"
                  f"给定标准正态上侧 0.025 分位数 {z_given}、t(3) 上侧 0.025 分位数 {t_given}。"
                  "求总体均值的 95% 双侧置信区间。", "mean-ci-unknown-variance",
                  _step("distribution", "选择枢轴量的分布", 2, "t", "theorem-6.4.3",
                        "正态总体方差未知，标准误用样本标准差估计，枢轴量服从 t 分布。",
                        choices=distribution_choices, misconception=("unknown_variance_z", ("z",))),
                  _step("df", "写出自由度", 1, 4 - 1, "theorem-6.4.3",
                        "样本均值的 t 枢轴量自由度为 n−1。", misconception=("wrong_degrees_of_freedom", ("4",))),
                  _step("lower", "区间下限", 1, f"{float(10 - unknown_margin):.3f}", "mean-ci-unknown-variance",
                        "样本均值减去给定 t 分位数乘以 S/√n。"),
                  _step("upper", "区间上限", 1, f"{float(10 + unknown_margin):.3f}", "mean-ci-unknown-variance",
                        "样本均值加上给定 t 分位数乘以 S/√n。")),
        _question("mean-known", "总体方差已知的均值区间",
                  f"从单个正态总体抽取 4 个独立观测。样本均值为 16，已知总体标准差为 2。"
                  f"给定标准正态上侧 0.025 分位数 {z_given}、t(3) 上侧 0.025 分位数 {t_given}。"
                  "求总体均值的 95% 双侧置信区间。", "mean-ci-known-variance",
                  _step("distribution", "选择枢轴量的分布", 1, "z", "corollary-6.4.1",
                        "总体标准差已知，使用该标准差构成标准正态枢轴量。",
                        choices=distribution_choices),
                  _step("lower", "区间下限", 2, f"{float(16 - known_margin):.2f}", "mean-ci-known-variance",
                        "样本均值减去给定标准正态分位数乘以 σ/√n。"),
                  _step("upper", "区间上限", 2, f"{float(16 + known_margin):.2f}", "mean-ci-known-variance",
                        "样本均值加上给定标准正态分位数乘以 σ/√n。")),
        _question("variance-distribution", "正态样本方差的抽样分布",
                  "从方差为 4 的正态总体抽取 5 个独立观测，按 n−1 分母计算的样本方差为 9。"
                  "写出正态样本方差按理论方差标准化后所用的枢轴量分布、自由度和观测值。",
                  "theorem-6.4.2",
                  _step("distribution", "选择标准化后的分布", 1, "chi2", "theorem-6.4.2",
                        "正态样本离差平方和除以总体方差后服从 χ² 分布。",
                        choices=distribution_choices),
                  _step("df", "写出自由度", 2, 5 - 1, "theorem-6.4.2",
                        "以从样本估计的均值为中心，自由度为 n−1。", misconception=("wrong_degrees_of_freedom", ("5",))),
                  _step("statistic", "给出枢轴量的观测值", 2, Rational((5 - 1) * 9, 4), "theorem-6.4.2",
                        "计算 (n−1)S²/σ²。")),
        _question("square-branches", "平方变换的两个分支",
                  "X 在 [−2,2] 上均匀分布，Y=X²。求 P(Y≤1)，并写出 y=1 的有效逆分支个数。",
                  "transform-square",
                  _step("branches", "填写有效逆分支个数", 2, len((-sqrt(1), sqrt(1))), "transform-square",
                        "−1 和 1 都在 X 的支持范围内。", misconception=("transform_branches", ("1",))),
                  _step("probability", "求 P(Y≤1)", 3, Rational(1 - (-1), 2 - (-2)), "transform-one-variable",
                        "将 Y≤1 改写为 −1≤X≤1，再用区间长度比。")),
    )


class QuizInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: Literal[3, 4] = 4
    duration_minutes: int | None = Field(default=None, ge=5, le=120, strict=True)
    untimed: bool = False


class QuizResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confidence: Literal[0.6, 0.8, 0.95] | None = None
    answers: dict[str, Annotated[str, StringConstraints(max_length=80)]] = Field(default_factory=dict, max_length=4)


class ResponsesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    responses: dict[str, QuizResponse] = Field(default_factory=dict, max_length=4)


def _select_questions(store, count, bank):
    by_knowledge = {question["knowledge_id"]: question for question in bank}
    selected = []
    now = store.clock()
    for item in store.get_review_queue():
        question = by_knowledge.get(item["knowledge_id"])
        if question is not None and (datetime.fromisoformat(item["due_at"]) <= now
                                     or item["recent_same_miss_count"] or item["high_confidence_wrong"]):
            selected.append(question)
    selected.extend(question for question in bank if question not in selected)
    return selected[:count]


def _matches_number(actual, expected):
    actual = actual.replace("−", "-").replace("％", "%").replace(" ", "")
    if not NUMBER.fullmatch(actual):
        return False
    try:
        value = Rational(actual.removesuffix("%"))
    except (ValueError, ZeroDivisionError):
        return False
    if actual.endswith("%"):
        value /= 100
    return abs(value - Rational(expected)) <= NUMBER_TOLERANCE


def _score(questions, responses, *, require_confidence):
    if responses.keys() - {question["id"] for question in questions}:
        raise HTTPException(422, "作答包含本卷不存在的题号。")
    results, attempts = [], []
    for idx, question in enumerate(questions, start=1):
        response = responses.get(question["id"], {})
        confidence = response.get("confidence")
        answers = response.get("answers", {})
        if require_confidence and confidence is None:
            raise HTTPException(422, f"第 {idx} 题需选择把握程度。")
        if answers.keys() - {step["id"] for step in question["steps"]}:
            raise HTTPException(422, f"第 {idx} 题包含未定义的作答步骤。")
        steps, wrong_causes = [], set()
        for step in question["steps"]:
            actual = answers.get(step["id"], "").strip()
            expected = step["expected"]
            if choices := step.get("choices"):
                labels = {choice["value"]: choice["label"] for choice in choices}
                correct = actual == expected
                display_value = labels[expected]
                actual_label = labels.get(actual, actual)
            else:
                correct = _matches_number(actual, expected)
                display_value = expected
                actual_label = actual
            if actual and not correct and (misconception := step.get("misconception")):
                cause, values = misconception
                if any(actual == value if choices else _matches_number(actual, value) for value in values):
                    wrong_causes.add(cause)
            prefix = "得分。" if correct else "此步不符。" if actual else "此步未作答。"
            steps.append({
                "id": step["id"], "prompt": step["prompt"], "points": step["points"],
                "earned": step["points"] if correct else 0, "expected": display_value,
                "answer": actual_label, "reason": prefix + step["explanation"],
                "reference": get_item(step["reference_id"]),
            })
        points = sum(step["earned"] for step in steps)
        results.append({"question_id": question["id"], "points": points, "max_points": question["max_points"],
                        "confidence": confidence, "steps": steps})
        answered = any(answer.strip() for answer in answers.values())
        attempts.append({
            "run_id": question["id"], "knowledge_id": question["knowledge_id"],
            "correct": points == question["max_points"] if answered else None, "confidence": confidence,
            "step_results": steps, "wrong_causes": sorted(wrong_causes) if answered else [],
            "answer": answers, "variant_id": None,
        })
    return results, attempts


def _public_quiz(quiz, store):
    public_questions = []
    for question in quiz["questions"]:
        steps = [{key: step[key] for key in ("id", "prompt", "points", "choices") if key in step}
                 for step in question["steps"]]
        public_questions.append({key: question[key] for key in ("id", "title", "stem", "max_points")} | {"steps": steps})
    return {"server_now": store.clock().isoformat()} | quiz | {"questions": public_questions}


def build_practice_router(store: Store) -> APIRouter:
    initialize_assessment_timers(store)
    router = APIRouter(prefix="/api/practice/quizzes")
    bank = _question_bank()
    for question in bank:
        for item_id in {question["knowledge_id"]} | {step["reference_id"] for step in question["steps"]}:
            if get_item(item_id) is None:
                raise RuntimeError(f"微测引用了未核对的原书条目 {item_id}。")

    def list_current():
        with ASSESSMENT_LOCK:
            rows = annotate_timers(store, "quiz", store.list_quizzes())
            now = store.clock()
            expired_ids = [row["id"] for row in rows if row["status"] == "active"
                           and not row["paused"] and not row["untimed"]
                           and datetime.fromisoformat(row["deadline_at"]) <= now]
            for quiz_id in expired_ids:
                store.access_quiz(quiz_id, _score)
            return annotate_timers(store, "quiz", store.list_quizzes()) if expired_ids else rows

    def access(quiz_id, *, data=None, submit=False):
        responses = data.model_dump(exclude_unset=True).get("responses", {}) if data is not None else None
        with ASSESSMENT_LOCK:
            with store._connection() as connection:
                reject_paused_draft(connection, "quiz", quiz_id, responses=responses, submit=submit)
            protect_deadlines(store, "quiz", quiz_id)
            quiz = access_timed_assessment(store.access_quiz, quiz_id, _score, responses=responses, submit=submit)
            if quiz is None:
                raise HTTPException(404, "微测卷不存在。")
            return _public_quiz(annotate_timers(store, "quiz", [quiz])[0], store)

    @router.get("")
    def list_quizzes():
        return {"quizzes": list_current()}

    @router.post("", status_code=201)
    def start_quiz(response: Response, data: QuizInput | None = None):
        data = data or QuizInput()
        with ASSESSMENT_LOCK:
            list_current()
            questions = _select_questions(store, data.count, bank)
            duration = data.duration_minutes or QUIZ_MINUTES
            protect_deadlines(store)
            try:
                quiz, created = store.start_quiz(questions, UNTIMED_MINUTES if data.untimed else duration)
            except ActiveAssessmentError:
                raise HTTPException(409, "已有进行中的模拟卷，刷新后可继续作答。") from None
            if created:
                register_timer(store, "quiz", quiz["id"], duration, data.untimed)
            else:
                response.status_code = 200
            return _public_quiz(annotate_timers(store, "quiz", [quiz])[0], store)

    @router.get("/{quiz_id}")
    def get_quiz(quiz_id: str):
        return access(quiz_id)

    @router.patch("/{quiz_id}")
    def save_draft(quiz_id: str, data: ResponsesInput):
        return access(quiz_id, data=data)

    @router.post("/{quiz_id}/pause")
    def pause_quiz(quiz_id: str):
        with ASSESSMENT_LOCK:
            change_timer(store, "quiz", quiz_id, pause=True)
            return access(quiz_id)

    @router.post("/{quiz_id}/resume")
    def resume_quiz(quiz_id: str):
        with ASSESSMENT_LOCK:
            change_timer(store, "quiz", quiz_id, pause=False)
            return access(quiz_id)

    @router.post("/{quiz_id}/submit")
    def submit_quiz(quiz_id: str, data: ResponsesInput):
        return access(quiz_id, data=data, submit=True)

    @router.post("/{quiz_id}/abort", status_code=204)
    def abort_quiz(quiz_id: str):
        abort_assessment(store, "quiz", quiz_id)
        return Response(status_code=204)

    return router
