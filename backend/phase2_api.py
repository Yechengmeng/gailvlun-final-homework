"""Local HTTP contracts for diagnosis, retests, and progress."""

import base64
import binascii
import re
from time import perf_counter
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.agents import Workflow, public_diagnosis, redact, visible_trace
from backend.llm import LLMConfig
from backend.storage import Store
from backend.teaching import CASES, case_hints, grade_variant
from backend.tools.dual_verify import MAX_TRIALS
from backend.tools.textbook import get_item, search_textbook

Mode = Literal["multi", "single"]
Case = Literal[*CASES]
Confidence = Literal[0.6, 0.8, 0.95]


class SessionInput(BaseModel):
    mode: Mode = "multi"


class DiagnosisInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem: str = Field(default="", max_length=6000)
    derivation: str = Field(default="", max_length=12000)
    steps: list[dict | str] = Field(default_factory=list, max_length=64)
    image_data_url: str | None = Field(default=None, max_length=2_800_000)
    mode: Mode | None = None
    case: Case | None = None
    context: dict = Field(default_factory=dict)
    parameters: dict | None = None
    n_trials: int = Field(default=50_000, ge=1, le=MAX_TRIALS)
    seed: int = Field(default=20_261_128, ge=0, le=2**63 - 1)
    claimed_probability: float | None = Field(default=None, ge=0, le=1)
    variant_only: bool = False

    @model_validator(mode="after")
    def check_submission(self):
        if self.variant_only and (not self.case or self.derivation.strip() or self.steps or self.image_data_url):
            raise ValueError("独立复测入口仅接受预置案例，不能同时提交推导或图片。")
        if not self.variant_only and not any((self.problem.strip(), self.derivation.strip(), self.steps, self.image_data_url)):
            raise ValueError("请提交题目、推导或图片。")
        if self.derivation.strip() and self.steps:
            raise ValueError("请在 derivation 和 steps 中任选一种。")
        if self.image_data_url is not None:
            match = re.fullmatch(r"data:image/(png|jpeg);base64,([A-Za-z0-9+/]+={0,2})", self.image_data_url)
            if not match:
                raise ValueError("请提交 PNG 或 JPEG 的 Base64 data URL。")
            try:
                data = base64.b64decode(match.group(2), validate=True)
            except binascii.Error as error:
                raise ValueError("图片 Base64 无法读取。") from error
            signature = b"\x89PNG\r\n\x1a\n" if match.group(1) == "png" else b"\xff\xd8\xff"
            if not data.startswith(signature):
                raise ValueError("图片格式与声明的 MIME 类型不符。")
        return self

    def numbered_steps(self):
        if self.derivation.strip():
            lines = [line.strip() for line in self.derivation.splitlines() if line.strip()]
        else:
            lines = self.steps
        if len(lines) > 64:
            raise ValueError("一次最多审计 64 行。")
        numbered = []
        seen = set()
        for index, item in enumerate(lines, start=1):
            step = item if isinstance(item, dict) else {"text": item}
            line = step.get("line", index)
            if type(line) is not int or not 1 <= line <= 64 or line in seen:
                raise ValueError("步骤行号须在 1–64 之间且不重复。")
            seen.add(line)
            numbered.append(step | {"line": line})
        return sorted(numbered, key=lambda step: step["line"])


class AttemptInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: dict[str, str | int | float | bool]
    confidence: Confidence | None = None
    used_hint: bool = False

    @model_validator(mode="after")
    def check_confidence(self):
        if not self.used_hint and self.confidence is None:
            raise ValueError("独立复测请填 60%、80% 或 95% 的把握程度。")
        return self


def phase2_router(store: Store, config: LLMConfig | None):
    router = APIRouter(prefix="/api", tags=["Phase 2"])

    def session_or_404(session_id):
        session = store.get_session(session_id)
        if session is None:
            raise HTTPException(404, "会话不存在。")
        return session

    def diagnosis_or_404(session_id, run_id):
        diagnosis = store.get_diagnosis(session_id, run_id)
        if diagnosis is None:
            raise HTTPException(404, "诊断记录不存在。")
        return diagnosis

    @router.get("/textbook/items")
    def textbook_items(
        q: Annotated[str, Query(max_length=300)] = "",
        error_code: Annotated[str | None, Query(max_length=80)] = None,
        chain: Annotated[int | None, Query(ge=1, le=4)] = None,
        limit: Annotated[int, Query(ge=1, le=20)] = 5,
    ):
        return search_textbook(query=q, error_code=error_code, chain=chain, limit=limit)

    @router.get("/textbook/items/{item_id}")
    def textbook_item(item_id: str):
        item = get_item(item_id)
        if item is None:
            raise HTTPException(404, "教材条目不存在或尚未核对。")
        return item

    @router.post("/sessions", status_code=201)
    def create_session(data: SessionInput):
        return store.create_session(data.mode)

    @router.get("/sessions")
    def sessions():
        return {"sessions": store.list_sessions()}

    @router.get("/sessions/{session_id}")
    def session_details(session_id: str):
        return session_or_404(session_id) | {"messages": store.get_messages(session_id)}

    @router.patch("/sessions/{session_id}")
    def change_session_mode(session_id: str, data: SessionInput):
        updated = store.set_session_mode(session_id, data.mode)
        if updated is None:
            raise HTTPException(404, "会话不存在。")
        return updated

    @router.post("/sessions/{session_id}/diagnoses", status_code=201)
    def diagnose(session_id: str, data: DiagnosisInput):
        session = session_or_404(session_id)
        if data.image_data_url and config is None:
            raise HTTPException(503, "请在项目根目录配置 .env 并重启后端以使用图片识别。")
        try:
            steps = data.numbered_steps()
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        run = Workflow(store, session_id, data.mode or session["mode"],
                       None if data.variant_only else config)
        try:
            diagnosis = run.diagnose(
                data.problem, steps, data.case, data.context, data.parameters,
                data.n_trials, data.seed, data.claimed_probability, data.image_data_url,
            )
        except (TypeError, ValueError) as error:
            raise HTTPException(422, redact(str(error), config)[:220]) from error
        if data.variant_only:
            diagnosis["retest_only"] = True
        store.save_diagnosis(session_id, run.run_id, diagnosis)
        store.add_message(session_id, "user", redact({
            "run_id": run.run_id, "problem": data.problem, "steps": steps, "has_photo": bool(data.image_data_url),
        }, config))
        visible = public_diagnosis(diagnosis)
        store.add_message(session_id, "assistant", visible)
        return visible

    @router.get("/sessions/{session_id}/diagnoses/{run_id}")
    def diagnosis_details(session_id: str, run_id: str):
        payload = diagnosis_or_404(session_id, run_id)
        hints = {}
        for message in store.get_messages(session_id):
            content = message["content"]
            if (message["role"] == "assistant" and isinstance(content, dict)
                    and content.get("kind") == "hint" and content.get("run_id") == run_id):
                hints[content["level"]] = content
        return public_diagnosis(payload) | {
            "hint_level": store.get_hint_level(session_id, run_id),
            "hints": [hints[level] for level in sorted(hints)],
            "attempt": store.get_attempt(session_id, run_id),
        }

    @router.post("/sessions/{session_id}/diagnoses/{run_id}/hints")
    def advance_hint(session_id: str, run_id: str):
        started = perf_counter()
        diagnosis = diagnosis_or_404(session_id, run_id)
        if diagnosis.get("retest_only"):
            raise HTTPException(409, "本次是无提示复测。")
        spec = CASES.get(diagnosis["case"])
        if spec is None:
            raise HTTPException(422, "当前题目没有配置四级提示。请先明确所用的题型和条件。")
        level = store.advance_hint(session_id, run_id)
        hints = case_hints(diagnosis["case"], diagnosis["_verification"]["parameters"])
        result = {"run_id": run_id, "level": level,
                  "text": diagnosis["first_question"] if level == 1 else hints[level - 1]}
        if level == 4:
            result["verification"] = diagnosis["_verification"]
        store.add_message(session_id, "assistant", {"kind": "hint"} | result)
        store.add_trace(session_id, run_id, diagnosis["mode"], "Tutor" if diagnosis["mode"] == "multi" else "SingleAgent",
                        "hint", {"level": level}, {"text": result["text"]},
                        round((perf_counter() - started) * 1000))
        return result

    @router.post("/sessions/{session_id}/diagnoses/{run_id}/attempts", status_code=201)
    def attempt_variant(session_id: str, run_id: str, data: AttemptInput):
        started = perf_counter()
        diagnosis = diagnosis_or_404(session_id, run_id)
        if diagnosis["variant"] is None:
            raise HTTPException(422, "当前诊断没有结构变式。")
        existing = store.get_attempt(session_id, run_id)
        if existing is not None:
            return existing
        variant_id = diagnosis["variant"]["id"]
        result = grade_variant(variant_id, data.answers)
        if result["correct"] is None:
            raise HTTPException(422, {
                "message": "请完成所有步骤，数值可填小数或分数。",
                "fields": [step["id"] for step in result["step_results"] if step["correct"] is None],
            })
        record = store.record_attempt(
            session_id, run_id, diagnosis["knowledge_id"], result["correct"], data.used_hint,
            data.confidence, result["step_results"], diagnosis["_wrong_causes"] if not result["correct"] else [],
            answer=redact(data.answers, config), variant_id=variant_id,
        )
        store.add_trace(session_id, run_id, diagnosis["mode"], "Assessor" if diagnosis["mode"] == "multi" else "SingleAgent",
                        "grade_variant", {"variant_id": variant_id, "used_hint": record["used_hint"]},
                        {"attempt_id": record["id"], "correct": record["correct"], "independent": record["independent"]},
                        round((perf_counter() - started) * 1000))
        return record

    @router.get("/sessions/{session_id}/trace")
    def trace(session_id: str, run_id: str | None = None):
        session_or_404(session_id)
        events = store.get_trace(session_id, run_id)
        levels = {key: store.get_hint_level(session_id, key) for key in {event["run_id"] for event in events}}
        return {"events": [visible_trace(event, levels[event["run_id"]]) for event in events]}

    @router.get("/mastery")
    def mastery():
        return {"items": store.get_mastery()}

    @router.get("/mastery/{knowledge_id}")
    def mastery_item(knowledge_id: str):
        if get_item(knowledge_id) is None:
            raise HTTPException(404, "知识点不存在。")
        return store.get_mastery(knowledge_id)

    @router.get("/calibration")
    def calibration():
        return store.get_calibration()

    @router.get("/review-queue")
    def review_queue():
        return {"items": store.get_review_queue()}

    return router
