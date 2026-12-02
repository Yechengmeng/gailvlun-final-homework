"""Timed mock-exam routes, deterministic grading, and solution export."""

from collections import Counter
from datetime import datetime
from secrets import randbits
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sympy import Rational

from backend.exam_questions import CHAPTER_YEARS, SOURCE_YEARS, chapter_titles, generate_exam
from backend.exam_timer import (
    ASSESSMENT_LOCK, DEFAULT_MINUTES, UNTIMED_MINUTES, abort_assessment, access_timed_assessment, annotate_timers, change_timer,
    initialize_assessment_timers, protect_deadlines, register_timer, reject_paused_draft, timer_label,
)
from backend.handwritten_exam import handwritten_row, initialize_handwritten, stored_exam
from backend.practice import NUMBER, _matches_number
from backend.storage import ActiveAssessmentError, Store
from backend.tools.textbook import get_item


EXAM_MINUTES = DEFAULT_MINUTES["exam"]
NOTICE = "按往年深圳卷题型与分值结构生成，非押题预测"
LOSS_NOTE = "按失分步骤归类，具体错因需结合推导核对。"
CAUSE_LABELS = {
    "unanswered": "未作答",
    "answer_format": "答案格式无法评分",
    "event_union": "并集与交集计数",
    "sampling_binomial": "有放回与无放回抽样",
    "expectation": "期望的线性性质",
    "joint_region": "联合、边缘分布或积分区域",
    "wrong_degrees_of_freedom": "抽样分布自由度",
    "event_independence": "独立性或重复观测",
    "transform_branches": "变换支持集与分支",
    "extrema_event": "最大值、最小值事件",
    "total_probability": "全概率公式",
    "conditional_direction": "条件概率方向",
    "density_normalization": "密度归一化",
    "variance_additivity": "独立变量方差相加",
    "standardization": "标准误或标准化",
    "clt_tail": "正态近似尾部方向",
    "sample_mean": "样本均值",
    "moment_equation": "矩估计方程",
    "likelihood": "似然函数与取极大值",
    "unknown_variance_z": "总体方差条件与枢轴分布",
    "interval_margin": "置信区间半宽",
    "interval_bounds": "置信区间端点",
    "sample_variance_n": "离差平方和与样本方差",
}


class ExamStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int | None = Field(default=None, ge=0, le=2**53 - 1, strict=True)
    duration_minutes: int | None = Field(default=None, ge=15, le=360, strict=True)
    untimed: bool = False


class ExamQuestionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confidence: Literal[0.6, 0.8, 0.95] | None = None
    answers: dict[str, Annotated[str, StringConstraints(max_length=80)]] = Field(default_factory=dict, max_length=10)


class ExamResponses(BaseModel):
    model_config = ConfigDict(extra="forbid")
    responses: dict[str, ExamQuestionResponse] = Field(default_factory=dict, max_length=17)


def _number_is_gradable(answer):
    answer = answer.replace("−", "-").replace("％", "%").replace(" ", "")
    if not NUMBER.fullmatch(answer):
        return False
    try:
        Rational(answer.removesuffix("%"))
    except (ValueError, ZeroDivisionError):
        return False
    return True


def _score(questions, responses, *, require_confidence):
    if responses.keys() - {question["id"] for question in questions}:
        raise HTTPException(422, "作答包含本卷不存在的题号。")
    results, attempts = [], []
    references = {}
    for question in questions:
        response = responses.get(question["id"], {})
        confidence = response.get("confidence")
        answers = response.get("answers", {})
        number = question["number"]
        if answers.keys() - {step["id"] for step in question["steps"]}:
            raise HTTPException(422, f"第 {number} 题包含未定义的作答步骤。")
        if require_confidence and confidence is None and any(value.strip() for value in answers.values()):
            raise HTTPException(422, f"第 {number} 题需选择把握程度。")
        steps = []
        has_gradable_answer = False
        recognized = set()
        for step in question["steps"]:
            answer = answers.get(step["id"], "").strip()
            expected = step["expected"]
            if choices := step.get("choices"):
                labels = {choice["value"]: choice["label"] for choice in choices}
                gradable = answer in labels
                correct = answer == expected
            else:
                gradable = _number_is_gradable(answer)
                correct = gradable and _matches_number(answer, expected)
            if gradable and not correct:
                for rejected_answer, diagnosis in step.get("misconceptions", {}).items():
                    matches = answer == rejected_answer if choices else _matches_number(answer, rejected_answer)
                    if matches:
                        recognized.add(diagnosis)
            if choices:
                answer, expected = labels.get(answer, answer), labels[expected]
            has_gradable_answer |= gradable
            if correct:
                cause, prefix = None, "得分。"
            elif not answer:
                cause, prefix = "unanswered", "此步未作答。"
            elif not gradable:
                cause, prefix = "answer_format", "此步答案格式无法评分。"
            else:
                cause, prefix = step["cause"], "此步不符。"
            reference_id = step["reference_id"]
            if reference_id not in references:
                references[reference_id] = get_item(reference_id)
            steps.append({"id": step["id"], "prompt": step["prompt"], "points": step["points"],
                          "earned": step["points"] if correct else 0, "expected": expected, "answer": answer,
                          "reason": prefix + step["explanation"], "reference": references[reference_id],
                          "cause": cause})
        points = sum(step["earned"] for step in steps)
        results.append({"question_id": question["id"], "chapter_id": question["chapter_id"],
                        "points": points, "max_points": question["max_points"], "confidence": confidence,
                        "steps": steps, "verification": question["verification"],
                        "verification_candidates": question["verification_candidates"]}
                       | ({"review": question["review"]} if question["review"] else {}))
        if has_gradable_answer:
            attempts.append({"run_id": question["id"], "knowledge_id": question["knowledge_id"],
                             "correct": points == question["max_points"], "confidence": confidence,
                             "step_results": steps, "wrong_causes": sorted(recognized),
                             "answer": answers, "variant_id": None})
    return results, attempts


def _report(graded):
    names = chapter_titles()
    earned, possible, causes = Counter(), Counter(), Counter()
    for question in graded:
        chapter = question["chapter_id"]
        earned[chapter] += question["points"]
        possible[chapter] += question["max_points"]
        for step in question["steps"]:
            if step["cause"]:
                causes[step["cause"]] += step["points"] - step["earned"]
    return {
        "questions": graded,
        "loss_note": LOSS_NOTE,
        "chapter_losses": [{"id": key, "label": names[key], "points": earned[key], "max_points": possible[key],
                            "lost": possible[key] - earned[key]} for key in sorted(possible)],
        "cause_losses": [{"id": key, "label": CAUSE_LABELS[key], "lost": lost}
                         for key, lost in sorted(causes.items(), key=lambda pair: (-pair[1], pair[0]))],
    }


def _public_exam(exam):
    public = {key: value for key, value in exam.items() if key not in {"seed", "questions", "results"}}
    questions = []
    for question in exam["questions"]:
        steps = [{key: step[key] for key in ("id", "prompt", "points", "choices") if key in step}
                 for step in question["steps"]]
        questions.append({key: question[key] for key in ("id", "title", "stem", "max_points", "kind", "number")}
                         | {"steps": steps})
    public.update(questions=questions, results=None, notice=NOTICE,
                  blueprint_years=SOURCE_YEARS, chapter_years=CHAPTER_YEARS)
    if exam["status"] != "active":
        public.update(seed=exam["seed"], results=_report(exam["results"]))
    return public


def _markdown(exam):
    lines = ["# 哈工大（深圳）概率论与数理统计模拟卷", "", NOTICE + "。", "",
             f"{timer_label(exam)}，闭卷，不使用计算器。得分 {exam['points']} / {exam['max_points']}。",
             f"生成种子 `{exam['seed']}`。", ""]
    graded = _report(exam["results"])
    for grouping, heading in (("chapter_losses", "按章节失分"), ("cause_losses", "按步骤错因失分")):
        lines.extend([f"## {heading}", ""])
        if grouping == "cause_losses":
            lines.extend([LOSS_NOTE, ""])
        lines.extend(f"- {row['label']}，失 {row['lost']} 分" for row in graded[grouping])
        if not graded[grouping]:
            lines.append("本卷无失分。")
        lines.append("")
    for question, result in zip(exam["questions"], graded["questions"], strict=True):
        lines.extend([f"## {question['number']}. {question['title']}（{result['points']} / {question['max_points']} 分）", "", question["stem"], ""])
        for step in question["steps"]:
            if step.get("choices"):
                lines.extend(f"- {choice['value']}. {choice['label']}" for choice in step["choices"])
        lines.extend(["", "### 标准答案与逐步评分", ""])
        for step in result["steps"]:
            lines.append(f"- {step['prompt']}（{step['earned']} / {step['points']} 分） **{step['expected']}**。{step['reason']}")
            if reference := step["reference"]:
                lines.append(f"  - 教材《{reference['title']}》，印刷 P.{reference['printed_page']}，PDF 第 {reference['pdf_page']} 页。")
        if result["verification"]:
            lines.extend(["", "### 独立抽样核对", ""])
            for check in result["verification"]:
                low, high = check["wilson_95"]
                lines.append(f"- {check['event']}，解析 {check['analytic_probability']:.6f}，Wilson 95% 区间 [{low:.6f}, {high:.6f}]，"
                             f"N={check['N']}，有效样本 n_eff={check['n_eff']}，{check['badge']}。")
            lines.append(result["verification"][0]["limitation"])
        lines.append("")
    return "\n".join(lines)


def _access_exam(store: Store, exam_id: str, *, responses=None, submit=False):
    with ASSESSMENT_LOCK:
        with store._connection() as connection:
            reject_paused_draft(connection, "exam", exam_id, responses=responses, submit=submit)
            paper = handwritten_row(connection, exam_id)
            if paper is not None and paper['enabled']:
                if responses is not None or submit:
                    raise HTTPException(409, '此卷使用纸笔作答，请在手写答卷区批改。')
                exam = stored_exam(connection, exam_id) | {"server_now": store._timestamp(), "handwritten_mode": True}
                return annotate_timers(store, "exam", [exam])[0]
        protect_deadlines(store, "exam", exam_id)
        exam = access_timed_assessment(store.access_exam, exam_id, _score, responses=responses, submit=submit)
        if exam is None:
            raise HTTPException(404, '模拟卷不存在。')
        return annotate_timers(store, "exam", [exam])[0]


def access_exam_for_read(store: Store, exam_id: str) -> dict:
    return _access_exam(store, exam_id)


def build_exam_router(store: Store) -> APIRouter:
    initialize_handwritten(store)
    initialize_assessment_timers(store)
    router = APIRouter(prefix="/api/practice/exams")

    def list_current():
        with ASSESSMENT_LOCK:
            rows = annotate_timers(store, "exam", store.list_exams())
            with store._connection() as connection:
                paper_ids = {row['exam_id'] for row in connection.execute(
                    'SELECT exam_id FROM exam_handwritten_submissions WHERE enabled = 1',
                )}
            now = store.clock()
            expired = [row["id"] for row in rows if row["status"] == "active" and row["id"] not in paper_ids
                       and not row["paused"] and not row["untimed"]
                       and datetime.fromisoformat(row["deadline_at"]) <= now]
            for exam_id in expired:
                access_exam_for_read(store, exam_id)
            if expired:
                rows = annotate_timers(store, "exam", store.list_exams())
            return [row | ({'handwritten_mode': True} if row['id'] in paper_ids else {}) for row in rows]

    def access(exam_id, data=None, *, submit=False):
        responses = data.model_dump(exclude_unset=True).get("responses", {}) if data is not None else None
        if submit and responses is None:
            responses = {}
        return _access_exam(store, exam_id, responses=responses, submit=submit)

    @router.get("")
    def list_exams():
        return {"exams": list_current()}

    @router.post("", status_code=201)
    def start_exam(response: Response, data: ExamStart | None = None):
        data = data or ExamStart()
        with ASSESSMENT_LOCK:
            for row in list_current():
                if row["status"] == "active":
                    exam = access(row["id"])
                    if exam["status"] == "active":
                        response.status_code = 200
                        return _public_exam(exam)
            seed = data.seed if data.seed is not None else randbits(53)
            duration = data.duration_minutes or EXAM_MINUTES
            protect_deadlines(store)
            try:
                exam, created = store.start_exam(generate_exam(seed), UNTIMED_MINUTES if data.untimed else duration, seed)
            except ActiveAssessmentError:
                raise HTTPException(409, "已有进行中的微测，刷新后可继续作答。") from None
            if created:
                register_timer(store, "exam", exam["id"], duration, data.untimed)
            else:
                response.status_code = 200
            return _public_exam(annotate_timers(store, "exam", [exam | {"server_now": store._timestamp()}])[0])

    @router.get("/{exam_id}")
    def get_exam(exam_id: str):
        return _public_exam(access(exam_id))

    @router.patch("/{exam_id}")
    def save_draft(exam_id: str, data: ExamResponses):
        return _public_exam(access(exam_id, data))

    @router.post("/{exam_id}/pause")
    def pause_exam(exam_id: str):
        with ASSESSMENT_LOCK:
            change_timer(store, "exam", exam_id, pause=True)
            return _public_exam(access(exam_id))

    @router.post("/{exam_id}/resume")
    def resume_exam(exam_id: str):
        with ASSESSMENT_LOCK:
            change_timer(store, "exam", exam_id, pause=False)
            return _public_exam(access(exam_id))

    @router.post("/{exam_id}/submit")
    def submit_exam(exam_id: str, data: ExamResponses | None = None):
        return _public_exam(access(exam_id, data, submit=True))

    @router.post("/{exam_id}/abort", status_code=204)
    def abort_exam(exam_id: str):
        abort_assessment(store, "exam", exam_id)
        return Response(status_code=204)

    @router.get("/{exam_id}/export")
    def export_exam(exam_id: str):
        exam = access(exam_id)
        if exam["status"] == "active":
            raise HTTPException(409, "交卷后可导出试卷与答案。")
        return Response(_markdown(exam), media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="shenzhen-exam-{exam_id}.md"'})

    return router
