"""Phase 2 diagnosis orchestration and the shared tool menu."""

import json
import re
from time import perf_counter
from uuid import uuid4

from openai import APIConnectionError

from backend.llm import LLMConfig, assistant_message, make_client, safe_error
from backend.teaching import CASES, case_hints, identify_case, public_variant
from backend.tools.dual_verify import verify_case
from backend.tools.symbolic_audit import audit_steps
from backend.tools.textbook import get_item, search_textbook


def tool(name, description, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object", "properties": properties,
                "required": list(required), "additionalProperties": False,
            },
        },
    }


CASE_SCHEMA = {"type": "string", "enum": list(CASES)}
REQUIRED_INPUTS = {
    "bayes_2_3_2": {"prior", "sensitivity", "false_positive_rate"},
    "reused_alarm": {"prior", "sensitivity", "false_positive_rate"},
    "sample_variance": {"n", "sigma"},
    "ci_7_2_1": {"n", "sample_mean", "sigma", "confidence"},
    "ci_7_2_2": {"observations", "confidence"},
    "sampling_distribution": {"N", "K", "n", "k", "replace"},
    "square_transform": {"threshold"},
    "exponential_extrema": {"n", "rate", "threshold", "statistic"},
    "normal_mean_test": {"n", "alpha", "effect", "alternative", "sigma_known"},
}
TOOLS = [
    tool("search_textbook", "Search verified HIT references and prerequisite ambiguities.", {
        "query": {"type": "string"}, "error_code": {"type": "string"},
        "chain": {"type": "integer", "enum": [1, 2, 3, 4]}, "limit": {"type": "integer"},
    }),
    tool("audit_steps", "Audit numbered steps. Use explicit left/right expressions or a probability rule where known.", {
        "steps": {"type": "array", "items": {"type": "object"}},
        "context": {"type": "object"},
    }, ["steps"]),
    tool("verify_case", "Compute an analytic result and independently simulate the supported case.", {
        "case": CASE_SCHEMA, "n_trials": {"type": "integer"}, "seed": {"type": "integer"},
        "claimed_probability": {"type": "number"}, "parameters": {"type": "object"},
    }, ["case"]),
    tool("public_variant", "Build an unhinted structural retest. This tool returns no answer.", {
        "case": CASE_SCHEMA, "sigma_known": {"type": "boolean"},
        "replace": {"type": "boolean"}, "statistic": {"type": "string", "enum": ["min", "max"]},
        "alternative": {"type": "string", "enum": ["two-sided", "greater", "less"]},
    }, ["case"]),
]
TOOL_FUNCTIONS = {
    "search_textbook": search_textbook,
    "audit_steps": audit_steps,
    "verify_case": verify_case,
    "public_variant": public_variant,
}
NORMALIZE = (
    "Preserve original line numbers and reasoning, including wrong equations. "
    "For mathematical lines produce left/right or expr. Use explicit multiplication with *. "
    "For recognizable probability rules, you may add rule: expectation_factorization, variance_additivity, "
    "event_independence, conditional_direction, unknown_variance_z, sample_variance_n, wrong_degrees_of_freedom, "
    "sampling_binomial, inverse_jacobian, transform_branches, extrema_event, test_critical_tail, test_error_type, p_value_definition. "
    "Step-level assumptions are student claims, not established facts. Do not invent givens. "
    "Write a short model_judgment only for text that cannot be formalized. "
    "Return only JSON with steps as an array of objects (line, text, and any parsed fields). "
    "Never supply numerical solutions yourself. Existing structured left/right values must stay unchanged."
)


def decode_object(content):
    value = (content or "").strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value, flags=re.S | re.I)
    if match:
        value = match.group(1)
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def redact(value, config: LLMConfig | None):
    if config is None:
        return value
    if isinstance(value, str):
        return value.replace(config.api_key, "[REDACTED]").replace(config.base_url, "[BASE_URL]")
    if isinstance(value, dict):
        return {redact(key, config): redact(item, config) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, config) for item in value]
    return value


def problem_audit_facts(problem: str):
    facts = {}
    text = re.sub(r"\s+", "", problem)
    if re.search(r"无放回|不放回", text):
        facts["replace"] = False
    elif re.search(r"有放回|放回并混匀|放回后混匀", text):
        facts["replace"] = True
    if re.search(r"双侧|(?:H1|H₁)[^。；,，]{0,28}(?:≠|!=|\\ne)", text):
        facts["alternative"] = "two-sided"
    elif re.search(r"右侧|右尾|(?:H1|H₁)[^。；,，]{0,28}>", text):
        facts["alternative"] = "greater"
    elif re.search(r"左侧|左尾|(?:H1|H₁)[^。；,，]{0,28}<", text):
        facts["alternative"] = "less"
    if alpha := re.search(r"(?:显著性水平=?|[αa]=)(0\.\d+)", text):
        facts["alpha"] = float(alpha.group(1))
    return facts


def summarize(value):
    # Leave structured trace data intact unless a model sent an unusually long turn.
    encoded = json.dumps(value, ensure_ascii=False, default=str)
    return value if len(encoded) <= 12000 else {"summary": encoded[:12000], "truncated": True}


class Workflow:
    def __init__(self, store, session_id: str, mode: str, config: LLMConfig | None):
        self.store = store
        self.session_id = session_id
        self.mode = mode
        self.config = config
        self.run_id = uuid4().hex
        self.model_calls = 0
        self.model_failures = []
        self.tool_cache = {}
        self.model_audit_steps = None

    def actor(self, name):
        return name if self.mode == "multi" else "SingleAgent"

    def trace(self, actor, event, arguments, output, started, tokens=None, revision=None):
        self.store.add_trace(
            self.session_id, self.run_id, self.mode, self.actor(actor), event,
            summarize(redact(arguments, self.config)), summarize(redact(output, self.config)),
            max(0, round((perf_counter() - started) * 1000)), tokens,
            redact(revision, self.config),
        )

    def invoke(self, actor, name, arguments):
        start = perf_counter()
        if name not in TOOL_FUNCTIONS:
            raise ValueError("未知的工具。")
        if name == "audit_steps" and (
            not isinstance(arguments.get("steps"), list) or len(arguments["steps"]) > 64
        ):
            raise ValueError("审计推导应包含至多 64 行。")
        key = (name, json.dumps(arguments, ensure_ascii=False, sort_keys=True))
        if key not in self.tool_cache:
            self.tool_cache[key] = TOOL_FUNCTIONS[name](**arguments)
            self.trace(actor, name, arguments, self.tool_cache[key], start)
        else:
            self.trace(actor, f"{name}:reuse", arguments, {"reused": True}, start)
        return self.tool_cache[key]

    def model_turn(self, client, actor, instruction, user_content, allowed, stop_after_tools=False):
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": user_content}]
        menus = [entry for entry in TOOLS if entry["function"]["name"] in allowed]
        for _ in range(4):
            request_summary = {"turn": len(messages), "tools": sorted(allowed), "multimodal": isinstance(user_content, list)}
            response, start = self.request_model(client, actor, messages, menus, request_summary)
            if response is None:
                return {}
            message = response.choices[0].message
            usage = response.usage
            tokens = {
                "prompt": usage.prompt_tokens, "completion": usage.completion_tokens, "total": usage.total_tokens,
            } if usage else None
            calls = message.tool_calls or []
            self.trace(actor, "model_response", request_summary, {
                "finish_reason": response.choices[0].finish_reason,
                "tool_names": [getattr(getattr(call, "function", None), "name", "") for call in calls],
                "content_summary": (message.content or "")[:700],
            }, start, tokens)
            if not calls:
                return decode_object(message.content)
            messages.append(assistant_message(message))
            dispatched = False
            for index, call in enumerate(calls):
                tool_start = perf_counter()
                name = getattr(getattr(call, "function", None), "name", "")
                try:
                    if name not in allowed or index >= 4:
                        raise ValueError("本轮工具不可用或调用数超出限制。")
                    arguments = json.loads(call.function.arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("工具参数必须是对象。")
                    output = self.invoke(actor, name, arguments)
                    if name == "audit_steps":
                        self.model_audit_steps = arguments["steps"]
                    self.trace(actor, "tool_dispatched", {"name": name}, {"success": True}, tool_start)
                    dispatched = True
                except (TypeError, ValueError, KeyError, ArithmeticError) as error:
                    output = {"error": redact(str(error), self.config)[:180]}
                    self.trace(actor, "tool_error", {"name": name}, output, tool_start)
                messages.append({
                    "role": "tool", "tool_call_id": call.id,
                    "content": json.dumps(output, ensure_ascii=False),
                })
            if stop_after_tools and dispatched:
                return {}
        self.trace(actor, "model_limit", {"max_rounds": 4}, {"fallback": "deterministic"}, perf_counter())
        self.model_failures.append("模型工具调用轮次用尽。")
        return {}

    def request_model(self, client, actor, messages, menus, request_summary):
        for attempt in (1, 2):
            started = perf_counter()
            self.model_calls += 1
            try:
                response = client.chat.completions.create(
                    model=self.config.model, messages=messages, max_tokens=4096,
                    **({"tools": menus} if menus else {}),
                )
                if not response.choices:
                    raise ValueError("模型返回了空 choices。")
                return response, started
            except Exception as error:
                detail = safe_error(error, self.config)
                retry = isinstance(error, APIConnectionError) and attempt == 1
                self.trace(
                    actor, "model_retry" if retry else "model_error",
                    request_summary | {"attempt": attempt}, {"error": detail}, started,
                )
                if not retry:
                    self.model_failures.append(detail)
                    return None, started

    def request_tool(self, client, actor, name, arguments):
        self.model_turn(
            client, actor,
            f"Call {name} once using the given JSON object as its arguments. "
            "Copy its fields and values exactly. Do not provide a written answer.",
            json.dumps(arguments, ensure_ascii=False), {name}, stop_after_tools=True,
        )

    def diagnose(
        self, problem, supplied_steps, case=None, context=None, parameters=None,
        n_trials=50000, seed=20261128, claimed_probability=None, image_data_url=None,
    ):
        full_context = dict(context or {})
        case = case or identify_case(problem)
        plan = {}
        model_result = {}
        started = perf_counter()
        input_data = {
            "problem": problem, "case": case, "students_steps": supplied_steps, "context": full_context,
            "verification": {"n_trials": n_trials, "seed": seed, "parameters": parameters},
        }
        model_input = json.dumps(redact(input_data, self.config), ensure_ascii=False)
        if image_data_url:
            model_input = [
                {"type": "text", "text": model_input + "\nTranscribe the student's solution before auditing it."},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]
        client = make_client(self.config) if self.config else None
        try:
            if client and self.mode == "single":
                model_result = self.model_turn(client, "SingleAgent", NORMALIZE + (
                    " Independently select a matching preset case only when the statement supports it. "
                    "Call audit_steps; you may also use search_textbook, verify_case and public_variant. "
                    "In the object include case (or null) and query (a short Chinese search keyword)."
                ), model_input, set(TOOL_FUNCTIONS))
                plan = model_result
            elif client and case is None:
                plan = self.model_turn(client, "Planner", (
                    "Return JSON only with case and query. Select a case only if supported: "
                    f"{', '.join(CASES)}. Otherwise case is null and query is the topic in Chinese. "
                    "Never supply numerical solutions."
                ), model_input, set())

            suggested = plan.get("case")
            if not isinstance(suggested, str) or suggested not in CASES:
                suggested = None
            if case is None and suggested and parameters and REQUIRED_INPUTS[suggested] <= parameters.keys():
                case = suggested
            spec = CASES.get(case, {})
            canonical = dict(spec.get("context", {})) | problem_audit_facts(problem)
            if parameters:
                # Noncanonical inputs can change the numerical relation or sample size.
                if case == "bayes_2_3_2":
                    canonical.pop("conditional_equal", None)
                if case == "ci_7_2_2" and isinstance(parameters.get("observations"), list):
                    canonical["sample_size"] = len(parameters["observations"])
                if case in ("sampling_distribution", "exponential_extrema", "normal_mean_test"):
                    for key in ("replace", "statistic", "alpha", "alternative"):
                        if key in parameters:
                            canonical[key] = parameters[key]
                    if "sigma_known" in parameters:
                        canonical["variance_known"] = parameters["sigma_known"]
            facts = full_context.get("facts", {})
            if isinstance(facts, dict):
                full_context["facts"] = facts | canonical
            full_context.update(canonical)
            query = str(plan.get("query") or spec.get("keyword") or problem)[:300]
            chain_args = {"chain": spec["chain"]} if "chain" in spec else {}
            self.trace("Planner", "plan", {"problem": problem, "photo": bool(image_data_url)}, {
                "case": case, "suggested_case": suggested, "chain": spec.get("chain"), "verified_context": canonical,
            }, started)

            search_args = {"query": query, **chain_args}
            if client and self.mode == "multi":
                self.request_tool(client, "Textbook", "search_textbook", search_args)
            textbook = self.invoke("Textbook", "search_textbook", search_args)
            if client and self.mode == "multi":
                audit_input = json.dumps(redact(
                    input_data | {"case": case, "context": full_context}, self.config,
                ), ensure_ascii=False)
                if image_data_url:
                    audit_input = [
                        {"type": "text", "text": audit_input + "\n先逐行转写学生推导。"},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ]
                model_result = self.model_turn(
                    client, "Diagnostic", NORMALIZE + " Call audit_steps before the final JSON.",
                    audit_input, {"audit_steps"},
                )
        finally:
            if client:
                client.close()

        steps, annotations = merge_steps(
            supplied_steps, model_result.get("steps") or self.model_audit_steps, bool(image_data_url),
        )
        if image_data_url and not steps:
            raise ValueError("未识别到可审计的推导行，请重新拍摄或补充文字。")
        audit = self.checked_audit(supplied_steps, steps, annotations, full_context, bool(image_data_url))

        error = next((step for step in audit["steps"] if step["status"] == "red"), None)
        if error is None:
            error = next((step for step in audit["steps"] if step["status"] == "yellow"), None)
        if error and error.get("error_code"):
            textbook = self.invoke("Textbook", "search_textbook", {
                "query": query, "error_code": error["error_code"], **chain_args,
            })
        reference = "mean-test-t" if case == "normal_mean_test" and canonical.get("variance_known") is False else spec.get("reference")
        if reference:
            textbook = textbook | {"case_reference": get_item(reference)}

        has_ambiguity = (not error or error["status"] == "yellow") and bool(textbook.get("ambiguities"))
        question = (
            textbook.get("disambiguation_question") if has_ambiguity else None
        ) or (spec["hints"][0] if spec else "你使用的关键条件是哪一句？请在题干或上一行推导中标出。")
        self.trace("Tutor", "teaching_plan", {"case": case, "potential_ambiguity": has_ambiguity}, {
            "short_question": question, "max_hint_level": 4,
        }, perf_counter())

        verification = None
        variant = None
        if spec:
            args = {"case": case, "n_trials": n_trials, "seed": seed}
            if parameters is not None:
                args["parameters"] = parameters
            if claimed_probability is not None:
                args["claimed_probability"] = claimed_probability
            variant_args = {"case": case}
            if case == "normal_mean_test":
                variant_args["sigma_known"] = canonical["variance_known"]
            for key in ("replace", "statistic", "alternative"):
                if key in canonical:
                    variant_args[key] = canonical[key]
            if self.config and self.mode == "multi":
                with make_client(self.config) as solver_client:
                    self.request_tool(solver_client, "Solver/Verifier", "verify_case", args)
                    verification = self.verify(args)
                    self.request_tool(solver_client, "Assessor", "public_variant", variant_args)
            else:
                verification = self.verify(args)
            variant = self.invoke("Assessor", "public_variant", variant_args)
            if not has_ambiguity:
                question = case_hints(case, verification["parameters"])[0]
        payload = {
            "run_id": self.run_id, "mode": self.mode, "case": case,
            "knowledge_id": reference if reference == "mean-test-t" else spec.get("knowledge_id"), "audit": audit, "textbook": textbook,
            "first_question": question, "variant": variant, "hint_level": 0,
            "lab_context": experiment_context(problem, verification, audit, n_trials, seed),
            "flipper_context": flipper_context(verification, problem, error),
            "model": {"configured": bool(self.config), "calls": self.model_calls, "failures": self.model_failures},
            "_verification": verification,
            "_wrong_causes": sorted({
                step["error_code"] for step in audit["steps"]
                if step["status"] in {"red", "yellow"} and step.get("error_code")
            }),
        }
        return redact(payload, self.config)

    def checked_audit(self, original, normalized, annotations, context, has_photo):
        if original:
            source = self.invoke("Diagnostic", "audit_steps", {"steps": original, "context": context})
        else:
            source = {"steps": [], "first_error_line": None}
        if normalized == original:
            proposed = {}
        else:
            parsed = self.invoke("Diagnostic", "audit_steps", {"steps": normalized, "context": context})
            proposed = {step["line"]: step for step in parsed["steps"]}
        rows = source["steps"] or [
            {"line": step["line"], "text": step.get("text", ""), "status": "unverified",
             "reason": "该行来自模型读图，需确认转写。", "error_code": None}
            for step in normalized
        ]
        result = []
        for row in rows:
            line = row["line"]
            if row["status"] != "unverified" or line not in (proposed.keys() | annotations.keys()):
                result.append(row)
                continue
            inferred = proposed.get(line, {})
            result.append(row | {"model_judgment": {
                "source": "model_image" if has_photo and not original else "model_transcription",
                "text": annotations.get(line) or inferred.get("reason"),
                "proposed_status": inferred.get("status"),
            }})
        return {"steps": result, "first_error_line": source["first_error_line"]}

    def verify(self, args):
        claim = args.get("claimed_probability")
        current = self.invoke("Solver/Verifier", "verify_case", args)
        if current["badge"] != "差异待核对":
            return current
        started = perf_counter()
        if claim is not None and abs(claim - current["analytic_probability"]) > 1e-12:
            revised = self.invoke("Solver/Verifier", "verify_case", args | {"claimed_probability": None})
            if revised["badge"] == "模拟与理论相容":
                reason = "所报概率与按题设事件及分母解析计算的值不同。固定抽样规则与随机种子，用解析值重新核对。"
                self.trace("Solver/Verifier", "revision", {"initial_badge": current["badge"]}, {
                    "initial_check": current.get("conflict_details"), "revised_badge": revised["badge"],
                }, started, revision=reason)
                return revised | {"initial_badge": current["badge"], "revision": reason}
        self.trace("Solver/Verifier", "conflict_review", {"initial_badge": current["badge"]}, {
            "checks": current.get("conflict_details"), "resolved": False,
        }, started, revision="缺少能判定应改哪一条假设的证据，保留待核对状态。")
        return current


def merge_steps(original, model_steps, has_image):
    by_line = {}
    annotations = {}
    if isinstance(model_steps, list):
        for entry in model_steps[:64]:
            if not isinstance(entry, dict) or type(entry.get("line")) is not int or not 1 <= entry["line"] <= 64:
                continue
            line = entry["line"]
            by_line[line] = {
                key: entry[key] for key in ("line", "text", "left", "right", "lhs", "rhs", "expr", "rule", "assumptions")
                if key in entry
            }
            if isinstance(entry.get("model_judgment"), str):
                annotations[line] = entry["model_judgment"][:1000]
    if not original and has_image:
        return sorted(by_line.values(), key=lambda entry: entry["line"]), annotations
    merged = []
    for index, step in enumerate(original, start=1):
        if isinstance(step, dict):
            line = step.get("line", index)
            parsed = by_line.get(line, {})
            merged.append(parsed | step | {"line": line})
        else:
            merged.append(by_line.get(index, {}) | {"line": index, "text": step})
    return merged, annotations


def public_diagnosis(payload):
    visible = {key: value for key, value in payload.items() if not key.startswith("_")}
    verification = payload["_verification"]
    visible["verification"] = public_verification(verification)
    if "lab_context" not in visible and verification is not None:
        visible["lab_context"] = experiment_context("", verification, payload["audit"], verification["N"], verification["seed"])
    return visible


def experiment_context(problem, verification, audit, n_trials, seed):
    """Pass experiment inputs to the frontend without exposing the analytic answer."""
    if verification is None:
        if not any(term in problem for term in ("三门", "羊门", "Monty", "monty")):
            return None
        random_host = any(term in problem for term in ("不知情", "随机开门", "随机在", "盲开"))
        return {"lab": "monty-hall", "params": {
            "rule": "random_goat" if random_host else "informed", "n_trials": n_trials, "seed": seed,
        }}

    case, inputs = verification["case"], verification["parameters"]
    if case == "sampling_distribution":
        return {"lab": "sampling", "params": sampling_flipper_parameters(inputs)}
    if case in ("square_transform", "exponential_extrema"):
        return {"lab": "distribution", "params": {"case": case, **inputs, "n_trials": n_trials, "seed": seed}}
    if case == "normal_mean_test":
        return {"lab": "power", "params": {
            **{key: inputs[key] for key in ("n", "alpha", "effect", "alternative", "sigma_known")},
            "compare": True,
        }}
    if case in ("bayes_2_3_2", "reused_alarm"):
        return {"lab": "bayes", "params": {
            **{key: inputs[key] for key in ("prior", "sensitivity", "false_positive_rate")},
            "n_trials": n_trials, "seed": seed, "compare": True,
        }}

    known = case == "ci_7_2_1"
    counters = {
        "unknown_variance_z": "z",
        "wrong_degrees_of_freedom": "wrong_df",
        "sample_variance_n": "biased_variance",
    }
    counterfactual = next((counters[step["error_code"]]
                           for step in audit["steps"]
                           if step["status"] in ("red", "yellow") and step["error_code"] in counters), "none")
    if case == "sample_variance" and counterfactual == "none":
        counterfactual = "biased_variance"
    if case == "ci_7_2_2" and counterfactual == "none" and inputs["critical"] != "t":
        counterfactual = "z"
    sample_count = len(inputs["observations"]) if case == "ci_7_2_2" else inputs["n"]
    params = {
        "n": sample_count, "confidence": inputs.get("confidence", .95), "variance_known": known,
        "counterfactual": counterfactual, "seed": seed,
        **{key: inputs[key] for key in ("mean", "sigma") if key in inputs},
    }
    return {"lab": "ci-coverage", "params": params}


def sampling_flipper_parameters(inputs):
    return dict(zip(("population", "successes", "draws", "observed", "replace"),
                    (inputs[key] for key in ("N", "K", "n", "k", "replace"))))


def flipper_context(verification, problem, error):
    if verification is None:
        group = {
            "sampling_binomial": "sampling", "conditional_direction": "alarm", "event_independence": "alarm",
            "unknown_variance_z": "interval", "wrong_degrees_of_freedom": "interval",
            "test_critical_tail": "test", "test_error_type": "test", "p_value_definition": "test",
        }.get(error.get("error_code") if error else None)
        return {"group": group, "params": {}} if group else None
    case, inputs = verification["case"], verification["parameters"]
    if case == "sampling_distribution":
        return {"group": "sampling", "params": sampling_flipper_parameters(inputs)}
    if case in ("bayes_2_3_2", "reused_alarm"):
        return {"group": "alarm", "params": {
            **{key: inputs[key] for key in ("prior", "sensitivity", "false_positive_rate")},
            "independent": False,
        }}
    if case == "normal_mean_test" and inputs["sigma_known"]:
        number = r"([-+]?\d+(?:\.\d+)?)"
        compact = re.sub(r"\s+", "", problem)
        observed = re.search(r"样本均值(?:为|=)" + number, compact)
        center = re.search(r"(?:H₀|H0)[:：]?(?:μ|\\mu)=" + number, compact)
        deviation = re.search(r"(?:总体标准差|σ)(?:为|=)" + number, compact)
        if observed and center and deviation and float(deviation.group(1)) > 0:
            mean, null, sigma = (float(match.group(1)) for match in (observed, center, deviation))
        else:
            return None
        return {"group": "test", "params": {
            "n": inputs["n"], "alpha": inputs["alpha"], "sigma": sigma,
            "null_mean": null, "observed_mean": mean, "alternative_mean": null + inputs["effect"] * sigma,
            "two_sided": inputs["alternative"] == "two-sided",
            "side": "left" if inputs["alternative"] == "less" or (inputs["alternative"] == "two-sided" and inputs["effect"] < 0) else "right",
        }}
    if case in ("ci_7_2_1", "ci_7_2_2", "sample_variance"):
        answer = verification["analytic_answer"]
        spread = inputs.get("sigma", answer.get("sample_std"))
        return {"group": "interval", "params": {
            "n": len(inputs["observations"]) if "observations" in inputs else inputs["n"],
            "confidence": inputs.get("confidence", .95), "variance_known": case == "ci_7_2_1",
            "mean": answer.get("sample_mean", inputs.get("mean", 0)),
            **({"sigma": spread, "sample_sd": spread} if spread is not None and spread > 0 else {}),
        }}
    return None


def public_verification(verification):
    return {
        key: verification[key] for key in (
            "badge", "N", "n_eff", "wilson_width", "width_limit", "needed_n_eff", "needed_N",
            "initial_badge", "revision", "limitation",
            "summary_check",
        ) if key in verification
    } if verification else None


def visible_trace(event, hint_level):
    if hint_level >= 4:
        return event
    output = event["output"]
    if event["event"] == "verify_case":
        return event | {"output": public_verification(output)}
    if event["event"] == "model_response":
        return event | {"output": {key: output[key] for key in ("finish_reason", "tool_names") if key in output}}
    if event["event"] in {"conflict_review", "revision"}:
        return event | {"output": {key: output[key] for key in ("revised_badge", "resolved") if key in output}}
    return event
