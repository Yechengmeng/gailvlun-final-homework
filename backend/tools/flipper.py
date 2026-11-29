"""Compare two interpretations of one question using the same inputs."""

from math import isfinite, sqrt

from scipy.stats import norm, t
from sympy import Rational

from backend.tools.dual_verify import BAYES_PARAMETERS, normal_test_metrics, sampling_probability
from backend.tools.textbook import get_item


def _number(params, key, label, default, minimum, maximum):
    value = params.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not minimum <= value <= maximum or not isfinite(value)):
        raise ValueError(f"{label}必须是 {minimum:g} 至 {maximum:g} 之间的有限数。")
    return float(value)


def _integer(params, key, label, default, minimum, maximum):
    value = params.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label}必须是 {minimum} 至 {maximum} 之间的整数。")
    return value


def _flag(params, key, default):
    value = params.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"{key} 必须是布尔值。")
    return value


def _metric(key, label, value, display="number"):
    metric = {"key": key, "label": label, "value": value, "format": display}
    if isinstance(value, Rational):
        exact = str(value)
        metric["value"] = float(value)
        if len(exact) <= 35:
            metric["exact"] = exact
    return metric


def _variant(condition, model, formulas, metrics, explanation, source_ids, lab=None, lab_note=None):
    sources = [get_item(item_id) for item_id in source_ids]
    return {
        "condition": condition, "model": model, "formulas": formulas, "metrics": metrics,
        "explanation": explanation, "sources": [source for source in sources if source and source.get("verified") is True],
        "lab": lab, "lab_note": lab_note,
    }


def _chart(title, x_label, y_label, series, logarithmic=False):
    return {
        "title": title, "x_label": x_label, "y_label": y_label, "logarithmic": logarithmic,
        "series": [{"label": label, "points": points} for label, points in series],
    }


def _sampling(params):
    population = _integer(params, "population", "总体数 N", 20, 1, 100_000)
    successes = _integer(params, "successes", "总体中的目标数 K", 5, 0, population)
    draws = _integer(params, "draws", "抽取数 n", 6, 1, min(population, 100))
    observed = _integer(params, "observed", "命中数 k", 2, 0, draws)
    replace = _flag(params, "replace", True)
    inputs = {"population": population, "successes": successes, "draws": draws, "observed": observed}
    proportion = Rational(successes, population)
    binomial_variance = draws * proportion * (1 - proportion)
    correction = Rational(population - draws, population - 1) if population > 1 else None
    hypergeometric_variance = binomial_variance * correction if correction is not None else Rational(0)
    binomial = [sampling_probability(population, successes, draws, k, True) for k in range(draws + 1)]
    hypergeometric = [sampling_probability(population, successes, draws, k, False) for k in range(draws + 1)]
    variants = [
        _variant("有放回", "二项分布", [
            r"X\sim\mathrm{Bin}(n,p),\quad p=K/N",
            r"P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}",
            r"\operatorname{Var}(X)=np(1-p)",
        ], [
            _metric("probability", "恰好命中 k 次的概率", binomial[observed], "probability"),
            _metric("variance", "方差", binomial_variance),
        ], "每次等可能地取一件并放回。总体组成保持不变，各次独立，命中概率一直是 K/N。",
            ["distribution-binomial"], {"lab": "sampling", "params": inputs | {"replace": True}}),
        _variant("无放回", "超几何分布", [
            r"X\sim\mathrm{Hypergeom}(N,K,n)",
            r"P(X=k)=\frac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}}",
            r"\operatorname{Var}(X)=np(1-p)\frac{N-n}{N-1}\quad(N>1)",
        ], [
            _metric("probability", "恰好命中 k 次的概率", hypergeometric[observed], "probability"),
            _metric("variance", "方差", hypergeometric_variance),
            _metric("correction", "有限总体修正（方差倍数）", correction),
        ], "取出的物品留在样本中。此前的命中次数会改变下一次的命中概率，等可能的无序样本用组合数计数。",
            ["distribution-hypergeometric"], {"lab": "sampling", "params": inputs | {"replace": False}}),
    ]
    pmf = _chart("命中次数分布", "命中次数", "概率", [
        ("有放回", [[k, float(probability)] for k, probability in enumerate(binomial)]),
        ("无放回", [[k, float(probability)] for k, probability in enumerate(hypergeometric)]),
    ])
    multipliers = [2 ** exponent for exponent in range(10)]
    convergence = _chart("总体增大时的概率对照", "总体数 N（对数刻度）", "恰好命中 k 次的概率", [
        ("有放回", [[population * scale, float(binomial[observed])] for scale in multipliers]),
        ("无放回", [[population * scale, float(sampling_probability(
            population * scale, successes * scale, draws, observed, False,
        ))] for scale in multipliers]),
    ], logarithmic=True)
    return {
        "params": inputs | {"replace": replace}, "active_index": int(not replace), "variants": variants,
        "stem": [f"一批有 {population} 件物品，其中 {successes} 件为目标件。", f"地随机抽取 {draws} 件，求恰好命中 {observed} 件目标件的概率。"],
        "takeaway": "两种规则的期望都是 np。有放回的方差乘以有限总体修正因子，就得到无放回方差。下图按相同比例扩大 N 和 K，固定 K/N、n 和 k，观察两种概率如何接近。",
        "charts": [pmf, convergence], "retest": "sampling_distribution",
    }


def _alarm(params):
    inputs = {key: _number(params, key, label, BAYES_PARAMETERS[key], 0, 1) for key, label in (
        ("prior", "先验缺陷概率"), ("sensitivity", "单次检出率"), ("false_positive_rate", "单次误报率"),
    )}
    independent = _flag(params, "independent", False)
    prior, sensitivity, false_positive = (Rational(str(value)) for value in inputs.values())
    can_simulate = float(prior * sensitivity + (1 - prior) * false_positive) > 0
    variants = []
    for separately in (True, False):
        true, false = (sensitivity ** 2, false_positive ** 2) if separately else (sensitivity, false_positive)
        double_alarm = prior * true + (1 - prior) * false
        posterior = prior * true / double_alarm if double_alarm else None
        likelihood = (r"P(A_1A_2\mid D)=s^2,\quad P(A_1A_2\mid D^c)=f^2" if separately else
                      r"A_2=A_1,\quad P(A_1A_2\mid D)=s,\quad P(A_1A_2\mid D^c)=f")
        explanation = ("分别固定有缺陷和无缺陷两组后，两次检测结果在组内独立，因此分别将两组的单次报警率平方。"
                       if separately else "第二次报警完全复制第一次结果。两次都报警等同于第一次报警，双报警只提供一次证据。")
        variants.append(_variant(
            "两次检测在各组内条件独立" if separately else "第二次复用第一次结果",
            "条件独立似然" if separately else "完全依赖的似然",
            [likelihood, r"P(D\mid A_1A_2)=\frac{P(D)P(A_1A_2\mid D)}{P(A_1A_2)}"],
            [_metric("true_likelihood", "有缺陷时两次都报警", true, "probability"),
             _metric("false_likelihood", "无缺陷时两次都报警", false, "probability"),
             _metric("posterior", "两次都报警后有缺陷的概率", posterior, "probability")],
            explanation, ["definition-2.4.1" if separately else "definition-2.1.1", "theorem-2.3.1"],
            {"lab": "bayes", "params": inputs | {"compare": True}} if can_simulate else None,
        ))
    return {
        "params": inputs | {"independent": independent}, "active_index": int(not independent), "variants": variants,
        "stem": [
            f"同一件产品记录两次检测。缺陷率为 {inputs['prior']:.6g}，单次检出率为 "
            f"{inputs['sensitivity']:.6g}，单次误报率为 {inputs['false_positive_rate']:.6g}。",
            "。已知两次都报警，求这件产品有缺陷的概率。",
        ],
        "takeaway": "先确定有缺陷和无缺陷两组各自的双报警似然。只有题设给出组内独立时，才能把两次似然相乘。双报警概率为零时，后验条件概率未定义。",
        "charts": [], "retest": "reused_alarm",
    }


def _interval(params):
    n = _integer(params, "n", "样本量", 8, 2, 5_000)
    confidence = _number(params, "confidence", "置信水平", 0.95, 0.0001, 0.9999)
    mean = _number(params, "mean", "样本均值", 12.15, -1e9, 1e9)
    sigma = _number(params, "sigma", "总体标准差", 0.2, 1e-9, 1e9)
    sample_sd = _number(params, "sample_sd", "样本标准差", 0.2, 1e-9, 1e9)
    variance_known = _flag(params, "variance_known", False)
    inputs = {"n": n, "confidence": confidence, "mean": mean, "sigma": sigma, "sample_sd": sample_sd}
    tail = (1 - confidence) / 2
    known_critical, unknown_critical = float(norm.isf(tail)), float(t.isf(tail, n - 1))

    def interval_metrics(critical, deviation):
        half_width = critical * deviation / sqrt(n)
        return [
            _metric("critical", "双侧临界值（正值）", critical),
            _metric("interval", "置信区间", [mean - half_width, mean + half_width], "interval"),
            _metric("width", "区间全宽", 2 * half_width),
        ]

    lab = {"n": n, "confidence": confidence, "mean": mean, "sigma": sigma}
    return {
        "params": inputs | {"variance_known": variance_known}, "active_index": int(not variance_known),
        "variants": [
            _variant("总体方差已知", "标准正态 Z 区间", [
                r"\frac{\bar X-\mu}{\sigma/\sqrt n}\sim N(0,1)",
                r"\bar x\pm z_{\alpha/2}\frac{\sigma}{\sqrt n}",
            ], interval_metrics(known_critical, sigma), "题设给出总体标准差 σ，用它标准化样本均值。",
                ["mean-ci-known-variance"], {"lab": "ci-coverage", "params": lab | {"variance_known": True, "counterfactual": "none"}}),
            _variant("总体方差未知", "Student t 区间", [
                r"\frac{\bar X-\mu}{S/\sqrt n}\sim t_{n-1}",
                r"\bar x\pm t_{\alpha/2}(n-1)\frac{s}{\sqrt n}",
            ], interval_metrics(unknown_critical, sample_sd) + [_metric("df", "自由度", n - 1)],
                "用分母为 n−1 的样本方差估计总体方差；在正态总体下，枢轴量有 n−1 个自由度。",
                ["mean-ci-unknown-variance", "theorem-6.4.3"], {"lab": "ci-coverage", "params": lab | {"variance_known": False, "counterfactual": "z"}}),
        ],
        "stem": [f"从正态总体独立抽取 {n} 个观测，样本均值为 {mean:.6g}。", f"。求总体均值的 {confidence:.4%} 双侧置信区间。"],
        "takeaway": "方差未知会同时改变枢轴分布和标准误。两种区间用相同标准差时，t 临界值使区间更宽；实际宽度还受样本标准差影响。",
        "charts": [], "retest": "ci_7_2_2",
    }


def _test(params):
    n = _integer(params, "n", "样本量", 25, 1, 5_000)
    alpha = _number(params, "alpha", "显著性水平", 0.05, 0.0001, 0.5)
    null_mean = _number(params, "null_mean", "原假设均值", 10, -1e9, 1e9)
    observed_mean = _number(params, "observed_mean", "样本均值", 10.8, -1e9, 1e9)
    alternative_mean = _number(params, "alternative_mean", "计算功效的真实均值", 10.6, -1e9, 1e9)
    sigma = _number(params, "sigma", "总体标准差", 2, 1e-9, 1e9)
    side = params.get("side", "right")
    if side not in ("right", "left"):
        raise ValueError("单侧方向须为 right（右侧）或 left（左侧）。")
    two_sided = _flag(params, "two_sided", False)
    effect = (alternative_mean - null_mean) / sigma
    z = (observed_mean - null_mean) / sigma * sqrt(n)
    one_sided = "greater" if side == "right" else "less"
    lab_note = ("功效实验可带入 −5 到 5 个标准差的效应。可调整真实均值或总体标准差后打开。"
                if abs(effect) > 5 else None)
    variants = []
    p_values = {"greater": float(norm.sf(z)), "less": float(norm.cdf(z)), "two-sided": float(2 * norm.sf(abs(z)))}
    for direction in (one_sided, "two-sided"):
        tail_condition, rejection, p_formula, explanation = {
            "greater": ("右侧单侧", r"H_1:\mu>\mu_0,\quad Z>z_\alpha", r"p=P_0(Z\ge z_{\mathrm{obs}})",
                        "检验均值是否偏大。把全部显著性水平 α 放在右尾，样本均值越大，p 值越小。"),
            "less": ("左侧单侧", r"H_1:\mu<\mu_0,\quad Z<-z_\alpha", r"p=P_0(Z\le z_{\mathrm{obs}})",
                     "检验均值是否偏小。把全部显著性水平 α 放在左尾，样本均值越小，p 值越小。"),
            "two-sided": ("双侧", r"H_1:\mu\ne\mu_0,\quad |Z|>z_{\alpha/2}", r"p=P_0(|Z|\ge |z_{\mathrm{obs}}|)",
                          "检验均值是否有偏离。两个尾部各分到 α/2，正向偏离和反向偏离都可能触发拒绝。"),
        }[direction]
        computed = normal_test_metrics(n, alpha, effect, direction)
        critical = computed["critical"]
        p_value = p_values[direction]
        in_alternative = {"greater": effect > 0, "less": effect < 0, "two-sided": effect != 0}[direction]
        lab = {"lab": "power", "params": {"n": n, "alpha": alpha, "effect": effect, "alternative": direction, "compare": True}}
        variants.append(_variant(
            tail_condition, "已知方差的均值 Z 检验", [
                r"Z=\frac{\bar X-\mu_0}{\sigma/\sqrt n}", rejection, p_formula,
                (r"1-\beta(\mu_1)=P_{\mu_1}(\text{reject }H_0)" if in_alternative
                 else r"P_{\mu_\star}(\text{reject }H_0)"),
            ], [
                _metric("z", "观测统计量 z", z),
                _metric("critical", "拒绝域边界", [critical["lower"], critical["upper"]], "cutoff"),
                _metric("p_value", "p 值", p_value),
                _metric("decision", "检验决定", "拒绝原假设" if p_value < alpha else "不拒绝原假设"),
                _metric("beta", "第二类错误概率 β" if in_alternative else "在指定均值下不拒绝的概率", computed["beta"], "probability"),
                _metric("power", "功效 1−β" if in_alternative else "在指定均值下拒绝的概率", computed["power"], "probability"),
            ], explanation, ["mean-test-z", "test-p-value", "test-errors"],
            None if lab_note else lab, lab_note,
        ))
    return {
        "params": {"n": n, "alpha": alpha, "null_mean": null_mean, "observed_mean": observed_mean,
                   "alternative_mean": alternative_mean, "sigma": sigma, "side": side, "two_sided": two_sided},
        "active_index": int(two_sided), "variants": variants,
        "stem": [f"对正态总体独立抽样 {n} 次，总体方差已知。检验原假设均值 {null_mean:.6g}，用显著性水平 {alpha:.6g} 进行",
                 "检验，比较 p 值和指定真实均值下的拒绝概率。"],
        "takeaway": "备择方向由问题预先确定。用样本均值计算 p 值，用选定的真实均值计算拒绝概率；当该均值属于备择时，拒绝概率就是功效。",
        "charts": [], "retest": "normal_mean_test",
    }


def compare_conditions(group: str, params: dict | None = None) -> dict:
    """Return both variants, the selected keyword, and any plot data."""
    calculators = {"sampling": _sampling, "alarm": _alarm, "interval": _interval, "test": _test}
    if not isinstance(group, str) or group not in calculators:
        raise ValueError("请选择有效的题干条件对照。")
    if params is not None and not isinstance(params, dict):
        raise ValueError("请以对象提供题干参数。")
    result = calculators[group](params or {})
    if params and (extra := params.keys() - result["params"].keys()):
        raise ValueError(f"不支持该组参数：{', '.join(sorted(extra))}。")
    return {"group": group, **result}
