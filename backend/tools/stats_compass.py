"""Rule-based selection of classical procedures for normal populations."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from backend.tools.textbook import get_item


Setting = Literal["yes", "no", "unknown"]
Alternative = Literal["two-sided", "less", "greater"]
ALTERNATIVES = {"two-sided": "双侧", "less": "左侧", "greater": "右侧"}
DEFAULT_STEPS = ("明确问题", "检查前提", "建立统计量", "确定分位数或 p 值", "回到原问题作答")


class CompassRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: Literal["estimate", "test"]
    parameter: Literal["mean", "variance"]
    design: Literal["one", "independent", "paired", "unknown"]
    normality: Setting = "unknown"
    sigma_known: Setting = "unknown"
    equal_variance: Setting = "unknown"
    alternative: Alternative = "two-sided"
    alpha: FiniteFloat = Field(default=0.05, gt=0, lt=1, strict=True)


METHODS = {
    "one_z": ("单样本 Z", "N(0, 1)", r"Z=\frac{\bar X-\mu_0}{\sigma/\sqrt n}",
              ("mean-ci-known-variance", "mean-test-z")),
    "one_t": ("单样本 t", "t(n−1)", r"T=\frac{\bar X-\mu_0}{S/\sqrt n}",
              ("mean-ci-unknown-variance", "mean-test-t")),
    "two_z": ("独立双样本 Z", "N(0, 1)",
              r"Z=\frac{\bar X_1-\bar X_2-\Delta_0}{\sqrt{\sigma_1^2/n_1+\sigma_2^2/n_2}}",
              ("mean-ci-known-variance", "mean-test-z")),
    "pooled_t": ("独立双样本合并方差 t", "t(n₁+n₂−2)",
                 r"T=\frac{\bar X_1-\bar X_2-\Delta_0}{S_p\sqrt{1/n_1+1/n_2}},\quad"
                 r"S_p^2=\frac{(n_1-1)S_1^2+(n_2-1)S_2^2}{n_1+n_2-2}",
                 ("pooled-mean-ci", "pooled-mean-test")),
    "welch_t": ("独立双样本 Welch t", "近似 t(ν)",
                 r"T=\frac{\bar X_1-\bar X_2-\Delta_0}{\sqrt{a+b}},\quad"
                 r"a=\frac{S_1^2}{n_1},\ b=\frac{S_2^2}{n_2},\quad"
                 r"\nu=\frac{(a+b)^2}{a^2/(n_1-1)+b^2/(n_2-1)}",
                 ("welch-mean-test", "welch-mean-test")),
    "paired_t": ("配对 t", "t(n−1)",
                 r"D_i=X_{1i}-X_{2i},\quad T=\frac{\bar D-\Delta_0}{S_D/\sqrt n}",
                 ("mean-ci-unknown-variance", "paired-mean-test")),
    "paired_z": ("配对 Z", "N(0, 1)",
                 r"D_i=X_{1i}-X_{2i},\quad Z=\frac{\bar D-\Delta_0}{\sigma_D/\sqrt n}",
                 ("mean-ci-known-variance", "mean-test-z")),
    "chi_square": ("单总体方差 χ²", "χ²(n−1)", r"Q=\frac{(n-1)S^2}{\sigma_0^2}",
                   ("variance-ci-chi-square", "variance-test-chi-square")),
    "variance_f": ("独立双样本方差比 F", "F(n₁−1, n₂−1)",
                   r"F=\frac{S_1^2/S_2^2}{r_0}", ("ratio-ci-f", "ratio-test-f")),
}


def parameter_name(spec: CompassRequest) -> str:
    if spec.parameter == "variance":
        return "总体方差 σ²" if spec.design == "one" else "总体方差比 σ₁²/σ₂²"
    return {"one": "总体均值 μ", "independent": "均值差 μ₁−μ₂", "paired": "配对均值差 μᴅ"}[spec.design]


def normalized_steps(*values: str) -> list[dict]:
    return [{"title": title, "text": value} for title, value in zip(DEFAULT_STEPS, values, strict=True)]


def _path(spec: CompassRequest) -> list[dict]:
    settings = {"yes": "是", "no": "否", "unknown": "未确定"}
    design = {"one": "单样本", "independent": "独立双样本", "paired": "配对双样本", "unknown": "未确定"}
    fields = [
        ("任务", "区间估计" if spec.goal == "estimate" else "假设检验"),
        ("参数", "均值" if spec.parameter == "mean" else "方差"),
        ("样本设计", design[spec.design]),
        ("差值总体正态" if spec.design == "paired" else "总体正态", settings[spec.normality]),
    ]
    if spec.parameter == "mean":
        fields.append(("差值总体 σ 已知" if spec.design == "paired" else "总体 σ 已知", settings[spec.sigma_known]))
        if spec.design == "independent" and spec.sigma_known == "no":
            fields.append(("两总体方差相等", settings[spec.equal_variance]))
    fields += [("方向", ALTERNATIVES[spec.alternative]), ("α", str(spec.alpha))]
    return [{"label": label, "value": value} for label, value in fields]


def _choice(spec: CompassRequest) -> tuple[str, str | None, str]:
    if spec.design == "unknown":
        return "missing", None, "先根据抽样或实验设计确定单样本、独立双样本还是配对样本。"
    if spec.parameter == "variance" and spec.design == "paired":
        return "unsupported", None, "配对观测可能相关，不能用独立双样本 F 法比较两个总体方差。若目标是差值方差，请把差值作为单样本。"
    if spec.normality == "unknown":
        return "missing", None, "先判断差值总体是否可视为正态。" if spec.design == "paired" else "先判断各样本对应的总体是否可视为正态。"
    if spec.normality == "no":
        return "unsupported", None, "当前正态总体方法的分布前提不成立。可结合数据、样本量和研究问题考虑其他方法。"
    if spec.parameter == "variance":
        if spec.design == "one":
            return "ready", "chi_square", "一个正态总体，均值未知时用样本方差构造 χ² 枢轴量。"
        return "ready", "variance_f", "两个独立正态样本的方差比经总体方差比校正后服从 F 分布。"
    if spec.sigma_known == "unknown":
        return "missing", None, "先确认题设是否给出所需的总体标准差。样本标准差不能当作已知总体标准差。"
    if spec.design == "paired":
        if spec.sigma_known == "yes":
            return "ready", "paired_z", "先按同一对象作差。题设给出差值总体标准差时，对差值使用单样本 Z。"
        return "ready", "paired_t", "先按同一对象作差，再对差值使用单样本 t。两列等长不能证明存在配对。"
    if spec.design == "one":
        if spec.sigma_known == "yes":
            return "ready", "one_z", "已知总体标准差，均值的标准化误差服从标准正态分布。"
        return "ready", "one_t", "总体标准差未知，用样本标准差估计后，统计量服从 t 分布。"
    if spec.sigma_known == "yes":
        return "ready", "two_z", "已知两个总体标准差。两样本独立，均值差的方差是两个样本均值方差之和。"
    if spec.equal_variance == "yes":
        return "ready", "pooled_t", "两个独立正态样本的总体方差未知但有依据认为相等，使用合并方差。"
    return "ready", "welch_t", "两个独立正态样本的总体方差未知，无法依据共同方差合并，采用 Welch 的近似自由度。"


def _method(spec: CompassRequest, method_id: str) -> tuple[dict, list[dict]]:
    name, distribution, formula, reference_ids = METHODS[method_id]
    estimating = spec.goal == "estimate"
    extension = method_id in {"two_z", "paired_z"} or (method_id in {"paired_t", "welch_t"} and estimating)
    if estimating:
        for from_, to in ((r"\mu_0", r"\mu"), (r"\Delta_0", r"\Delta"), (r"\sigma_0^2", r"\sigma^2"), ("{r_0}", "{r}")):
            formula = formula.replace(from_, to)
    method = {
        "id": method_id, "name": f"{name}{'区间估计' if estimating else '检验'}",
        "distribution": distribution, "formula": formula,
        "context": "补充方法，教材链接为公式基础" if extension else "HIT 教材对应方法",
    }
    if method_id == "welch_t":
        method["context"] = ("区间为补充方法。" if estimating else "HIT 例 8.5.2 解一给出统计量。") + "工作台保留近似自由度的小数部分。"
    reference = get_item(reference_ids[0 if estimating else 1])
    references = [{**reference, "relation": "foundation" if extension else "direct"}] if reference else []
    if method_id == "paired_t" and estimating and (paired := get_item(reference_ids[1])):
        references.append({**paired, "relation": "foundation"})
    return method, references


def _assumptions(spec: CompassRequest, method_id: str) -> list[str]:
    if spec.design == "paired":
        assumptions = ["同一对象或匹配对象组成一对，各对独立。", "各对差值来自同一正态总体。"]
    elif spec.design == "independent":
        assumptions = ["两组相互独立，各组为来自各自正态总体的独立同分布样本。"]
    else:
        assumptions = ["样本为来自同一正态总体的独立同分布观测。"]
    if method_id == "pooled_t":
        assumptions.append("有题设或领域根据认为两总体方差相等。")
    if method_id.endswith("_z"):
        assumptions.append({"one": "单个总体 σ 已知。", "independent": "两总体 σ₁、σ₂ 均已知。",
                            "paired": "差值总体 σᴅ 已知。"}[spec.design])
    if spec.parameter == "variance":
        assumptions.append("总体均值未知，用样本均值中心化计算样本方差。")
    return assumptions


def direction_rule(spec: CompassRequest) -> str:
    if spec.alternative == "two-sided":
        return "把 α 平分到左右两尾。"
    side = "左" if spec.alternative == "less" else "右"
    return f"把 α 全放在{side}尾。"


def decide(spec: CompassRequest) -> dict:
    status, method_id, reason = _choice(spec)
    result = {"status": status, "method": None, "reason": reason, "assumptions": [], "references": [],
              "steps": [], "path": _path(spec), "alpha": spec.alpha, "alternative": spec.alternative}
    if method_id is None:
        return result
    method, references = _method(spec, method_id)
    assumptions = _assumptions(spec, method_id)
    parameter = parameter_name(spec)
    alpha = f"α={spec.alpha:g}"
    direction = direction_rule(spec)
    if spec.goal == "test":
        hypotheses = {"two-sided": "H₀: θ=θ₀，H₁: θ≠θ₀", "less": "H₀: θ≥θ₀，H₁: θ<θ₀",
                      "greater": "H₀: θ≤θ₀，H₁: θ>θ₀"}
        steps = normalized_steps(f"以{parameter}为 θ，写 {hypotheses[spec.alternative]}，{alpha}。",
                                 " ".join(assumptions),
                                 f"代入边界 θ₀，写出观察统计量及其边界分布 {method['distribution']}。",
                                 f"{direction}求拒绝域和 p 值。",
                                 "p≤α 时拒绝 H₀，否则不拒绝 H₀。用题意描述证据支持的方向。")
    else:
        steps = normalized_steps(f"确定目标为{parameter}，置信水平为 1−α，{alpha}。", " ".join(assumptions),
                                 f"用样本量构造关于未知参数的枢轴量，参考分布 {method['distribution']}。"
                                 if method_id != "welch_t" else "用两组样本方差构造 Welch 统计量并计算近似自由度。",
                                 f"{direction}查相应分位数，再反解未知参数。",
                                 "报告点估计和区间。置信水平是重复抽样下区间覆盖真值的频率。")
    return result | {"method": method, "assumptions": assumptions, "references": references, "steps": steps}
