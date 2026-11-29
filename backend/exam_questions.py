"""Hand-calculable Shenzhen mock-exam templates and independent probability checks."""

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from random import Random

import numpy as np
from scipy import stats
from sympy import Max, Rational, binomial, diff, integrate, log, solve, symbols

from backend.tools.dual_verify import COMMON_ASSUMPTION_LIMITATION, _wilson_check
from backend.tools.textbook import get_item


BLUEPRINT = Path(__file__).resolve().parents[1] / "data" / "exams" / "shenzhen_blueprint.json"
SOURCE_YEARS = (2024, 2025)
CHAPTER_YEARS = (2021, 2023, 2024, 2025)
N_TRIALS = 30_000
MAX_CANDIDATES = 32
SUCCESS = "模拟与理论相容"


@lru_cache(maxsize=1)
def _blueprint():
    data = json.loads(BLUEPRINT.read_text(encoding="utf-8"))
    recent = [row for row in data["exams"] if row["year"] in SOURCE_YEARS]
    types = {"填空题": "fill", "选择题": "choice", "解答题": "written"}
    profiles = []
    for exam in recent:
        profile = {}
        for section in exam["sections"]:
            kind = types[section["type"]]
            points = [row["points"] for row in exam["items"] if row["type"] == section["type"]]
            if not section["verified"] or (len(points), sum(points)) != (section["count"], section["points"]):
                raise ValueError(f"深圳蓝图 {exam['year']} {section['type']} 分值结构未核对。")
            profile[kind] = points
        profiles.append(profile)
    if {exam["year"] for exam in recent} != set(SOURCE_YEARS) or profiles[0] != profiles[1]:
        raise ValueError("2024、2025 深圳卷未建立一致的模拟卷分值结构。")
    summary = data["summary"]
    if tuple(summary["years"]) != CHAPTER_YEARS:
        raise ValueError("章节分值汇总的年份与模拟卷配置不一致。")
    chapters = sorted(summary["chapters"], key=lambda row: -row["points"])
    return profiles[0], chapters


def chapter_titles():
    return {row["id"]: row["title"] for row in _blueprint()[1]}


def _step(key, prompt, points, expected, reference, explanation, cause, *, choices=None, misconceptions=()):
    row = {"id": key, "prompt": prompt, "points": points, "expected": str(expected),
           "reference_id": reference, "explanation": explanation, "cause": cause,
           "misconceptions": {str(value): label for value, label in misconceptions}}
    if choices:
        row["choices"] = [{"value": value, "label": label} for value, label in choices]
    return row


def _choice(rng, points, expected, distractors, reference, explanation, cause, *, misconceptions=()):
    labels = [str(expected), *map(str, distractors)]
    if len(labels) != len(set(labels)):
        raise ValueError("选择题有重复选项。")
    rng.shuffle(labels)
    choices = list(zip("ABCD", labels, strict=True))
    correct_key = next(key for key, value in choices if value == str(expected))
    value_keys = {label: key for key, label in choices}
    return _step("answer", "选出一个答案", points, correct_key, reference, explanation, cause,
                 choices=choices, misconceptions=[(value_keys[str(value)], label) for value, label in misconceptions])


def _question(key, chapter, stem, steps, *verification, review=None, knowledge=None):
    return {"id": key, "chapter_id": f"chapter-{chapter}", "stem": stem, "steps": steps,
            "max_points": sum(step["points"] for step in steps), "verification": list(verification),
            "knowledge_id": knowledge or steps[-1]["reference_id"], "review": review}


def _verify(rng, event, probability, draw, *, condition_probability=1.0):
    seed = rng.getrandbits(53)
    sample = np.random.default_rng(seed)
    hits, effective = draw(sample, N_TRIALS)
    verified = _wilson_check("shenzhen_mock", {}, seed, event, float(probability), None,
                             int(hits), N_TRIALS, int(effective), float(condition_probability))
    return verified | {"seed": seed, "limitation": COMMON_ASSUMPTION_LIMITATION}


def _union(rng, points):
    left = rng.randint(5, 8)
    both = rng.randint(1, 3)
    right = rng.randint(5, min(8, 12 - left + both))
    answer = Rational(left + right - both, 12)

    def draw(sample, n):
        index = sample.integers(0, 12, n)
        a = index < left
        b = (index < both) | ((index >= left) & (index < left + right - both))
        return np.count_nonzero(a | b), n

    stem = (f"从 12 张卡片中等可能地抽一张。记 A 为抽到有圆形标记的卡，B 为抽到有方形标记的卡。"
            f"有圆形标记的 {left} 张，有方形标记的 {right} 张，两种标记都有的 {both} 张。求 P(A∪B)。")
    return _question("event-union", 1, stem, [
        _step("answer", "填写概率", points, answer, "event-union",
              f"并集中交集只计一次，故 P(A∪B)=({left}+{right}−{both})/12={answer}。", "event_union")],
        _verify(rng, "抽到至少带一种标记的卡片", answer, draw))


def _sampling(rng, points):
    total = rng.choice((6, 8, 10))
    good = rng.randint(2, total // 2)
    replace = rng.choice((False, True))
    target = rng.choice((1, 2))
    p = Rational(good, total)
    with_replacement = binomial(2, target) * p**target * (1 - p)**(2 - target)
    without = binomial(good, target) * binomial(total - good, 2 - target) / binomial(total, 2)
    answer = with_replacement if replace else without
    regime = "每次抽完放回" if replace else "不放回"
    explanation = (f"两次独立，命中次数服从二项分布，概率为 C(2,{target})·({p})^{target}·(1−{p})^{2-target}={answer}。"
                   if replace else f"不放回，概率为 C({good},{target})C({total-good},{2-target})/C({total},2)={answer}。")

    def draw(sample, n):
        first = sample.integers(total, size=n)
        second = sample.integers(total if replace else total - 1, size=n)
        if not replace:
            second += second >= first
        hits = (first < good).astype(int) + (second < good)
        return np.count_nonzero(hits == target), n

    stem = f"盒中有 {total} 颗球，其中 {good} 颗为红球。均匀随机抽两次，{regime}。恰好抽到 {target} 颗红球的概率是多少？"
    reference = "distribution-binomial" if replace else "distribution-hypergeometric"
    mistaken = without if replace else with_replacement
    return _question("sampling", 3, stem, [_step("answer", "填写概率", points, answer, reference,
                                                    explanation, "sampling_binomial",
                                                    misconceptions=((mistaken, "sampling_binomial"),))],
                     _verify(rng, f"两次抽取恰好抽到 {target} 颗红球", answer, draw),
                     review=None if replace else {"case": "sampling_distribution", "params": {
                         "N": total, "K": good, "n": 2, "k": target, "replace": replace}},
                     knowledge="distribution-hypergeometric")


def _linear_expectation(rng, points):
    mean = rng.randint(-2, 4)
    factor = rng.choice((-3, -2, 2, 3))
    offset = rng.choice((-3, -1, 1, 3))
    answer = Rational(factor) * mean + offset
    stem = f"已知 E(X)={mean}，求 E(({factor})X+({offset}))。"
    return _question("linear-expectation", 5, stem, [
        _step("answer", "填写期望", points, answer, "expectation",
              f"由期望的线性性质得到 ({factor})×({mean})+({offset})={answer}。", "expectation")])


def _marginal_mass(rng, points):
    a = rng.randint(1, 3)
    b = rng.randint(1, 3)
    c = rng.randint(1, 3)
    d = 12 - a - b - c
    target = rng.choice((0, 1))
    answer = Rational(a + b if target == 0 else c + d, 12)
    stem = (f"按 (X,Y)=(0,0),(0,1),(1,0),(1,1) 的顺序，联合分布列依次为 "
            f"{a}/12、{b}/12、{c}/12、{d}/12。求 P(X={target})。")

    def draw(sample, n):
        pair = sample.choice(4, n, p=np.array([a, b, c, d]) / 12)
        return np.count_nonzero(pair // 2 == target), n

    return _question("joint-table", 4, stem, [
        _step("answer", "填写概率", points, answer, "4.2",
              f"固定 X={target}，把 Y 的两个取值对应的联合概率相加，结果为 {answer}。", "joint_region")],
        _verify(rng, f"联合抽样得到 X={target}", answer, draw))


def _sample_variance(rng, points):
    n = rng.choice((5, 9, 13))
    sigma2 = rng.choice((2, 4))
    df = Rational(n - 1)
    return _question("chi-square-df", 6,
                     f"从方差为 {sigma2} 的正态总体抽取容量为 {n} 的简单随机样本，样本方差为 S²（分母为 n−1）。求 (n−1)S²/{sigma2} 所服从的 χ² 分布的自由度。", [
        _step("answer", "填写自由度", points, df, "theorem-6.4.2",
              f"以样本均值为中心估计总体方差，损失一个自由度，故 n−1={df}。", "wrong_degrees_of_freedom",
              misconceptions=((n, "wrong_degrees_of_freedom"),))])


def _alarm_choice(rng, points):
    p = Rational(rng.randint(2, 4), 5)
    reused = rng.choice((False, True))
    condition = "后一个端口原样复制前一个端口的信号" if reused else "两个端口分别独立产生信号，各自报警概率均为 P(A)"
    answer, mistaken = (p, p**2) if reused else (p**2, p)

    def draw(sample, n):
        first = sample.random(n) < float(p)
        second = first if reused else sample.random(n) < float(p)
        return np.count_nonzero(first & second), n

    return _question("alarm-independence", 2, f"第一个端口报警事件为 A，P(A)={p}。设 B 为第二个端口报警事件。{condition}。求 P(A∩B)。", [
        _choice(rng, points, answer, (mistaken, 1 - p, 1), "definition-2.4.1",
                f"{'B 与 A 是同一个事件，交集就是 A' if reused else '两事件独立，交集概率为概率之积'}，故为 {answer}。",
                "event_independence", misconceptions=((mistaken, "event_independence"),))],
        _verify(rng, "两个端口同时报警", answer, draw))


def _transformed_uniform(rng, points):
    bound = rng.choice((3, 4, 5))
    x = rng.randint(1, bound - 1)
    left = rng.choice((0, -1, -bound))
    radius = rng.choice((Rational(x), Rational(2 * x + 1, 2)))
    cutoff = radius**2
    answer = (min(radius, bound) - max(-radius, left)) / (bound - left)

    def draw(sample, n):
        vals = sample.uniform(left, bound, n)
        return np.count_nonzero(vals**2 <= float(cutoff)), n

    distractors = (answer / 2, (1 + answer) / 2, 0)
    return _question("square-support", 3, f"X 在区间 [{left},{bound}] 上均匀分布，令 Y=X²。求 P(Y≤{cutoff})。", [
        _choice(rng, points, answer, distractors, "transform-square",
                f"$Y\\le {cutoff}$ 等价于 $-{radius}\\le X\\le {radius}$。与 $X$ 的取值范围取交集，用交集长度除以总区间长度，得 ${answer}$。",
                "transform_branches")], _verify(rng, f"均匀变量的平方不超过 {cutoff}", answer, draw))


def _extrema(rng, points):
    p = Rational(rng.choice((1, 2, 3)), 4)
    maximum = rng.choice((False, True))
    name = "max" if maximum else "min"
    other = 1 - (1 - p)**2 if maximum else p**2
    answer = p**2 if maximum else 1 - (1 - p)**2

    def draw(sample, n):
        values = sample.random((n, 2)) < float(p)
        return np.count_nonzero(values.all(axis=1) if maximum else values.any(axis=1)), n

    return _question("sample-extreme", 4,
                     f"X₁、X₂ 独立同分布且 P(X₁≤2)={p}。令 Y={name}(X₁,X₂)，求 P(Y≤2)。", [
        _choice(rng, points, answer, (other, p, 0), "extrema-independent",
                f"{'最大值不超过 2 要求两个变量都不超过 2' if maximum else '最小值超过 2 要求两个变量都超过 2'}。用独立性计算得 {answer}。",
                "extrema_event", misconceptions=((other, "extrema_event"),))],
        _verify(rng, f"{name}(X₁,X₂)≤2", answer, draw))


def _convolution(rng, points):
    a = rng.choice((2, 4, 6))
    b = a + rng.choice((2, 4))
    overlap = rng.choice((True, False))
    target = a // 2 if overlap else (a + b) // 2
    length = min(a, target) - max(0, target - b)
    answer = Rational(length, a * b)

    def draw(sample, n):
        x = sample.uniform(0, a, n)
        y = sample.uniform(0, b, n)
        # The requested point is centered in a width-one band that stays on a single linear segment.
        return np.count_nonzero((x + y >= target - .5) & (x + y <= target + .5)), n

    return _question("convolution", 4,
                     f"X、Y 相互独立，分别在 [0,{a}]、[0,{b}] 上均匀分布。求 Z=X+Y 的密度在 z={target} 处的值。", [
        _choice(rng, points, answer, (answer / 2, Rational(1, a), 0), "sum-convolution",
                f"卷积要求 0≤x≤{a} 且 0≤{target}−x≤{b}，交集长度为 {length}，乘以 1/({a}×{b}) 得 {answer}。",
                "joint_region")], _verify(rng, f"{target}−1/2≤X+Y≤{target}+1/2（线性密度段上的单位宽度）", answer, draw))


def _pivot_choice(rng, points):
    n = rng.choice((6, 10, 15))
    known = rng.choice((True, False))
    divisor = "σ" if known else "S"
    answer = "标准正态" if known else f"t({n-1})"
    options = (f"t({n})", f"t({n-1})" if known else "标准正态", f"χ²({n-1})")
    reference = "corollary-6.4.1" if known else "theorem-6.4.3"
    return _question("sampling-pivot", 6,
                     f"从 N(μ,σ²) 总体抽取容量为 {n} 的简单随机样本。S 为按分母 n−1 得到的样本标准差。统计量 √{n}(X̄−μ)/{divisor} 服从什么分布？", [
        _choice(rng, points, answer, options, reference,
                f"{'按总体标准差标准化' if known else '以样本标准差代替总体标准差，t 的自由度为 n−1'}，得 {answer}。",
                "unknown_variance_z", misconceptions=((options[0], "unknown_variance_z" if known else "wrong_degrees_of_freedom"),
                    (options[1], "unknown_variance_z")))])


def _screening(rng, points):
    prevalence = Rational(rng.choice((1, 2)), 5)
    sensitivity = Rational(rng.choice((3, 4)), 5)
    alarm_false = Rational(rng.choice((1, 2)), 5)
    reused = rng.choice((False, True))
    exponent = 1 if reused else 2
    pos_a, pos_b = sensitivity**exponent, alarm_false**exponent
    joint = prevalence * pos_a
    total = joint + (1 - prevalence) * pos_b
    posterior = joint / total
    text, event = ("第二块屏幕原样显示第一次结果，不做第二次实际检测。", "两个屏幕均报警") if reused else (
        "对同一零件做两次检测。在缺陷组内以及在无缺陷组内，两次报警事件各自相互独立，两次检测的灵敏度和误报率相同。",
        "两次检测均报警",
    )
    stem = (f"随机取一件产品，记 D 为产品有缺陷，P(D)={prevalence}。第一次检测的灵敏度为 {sensitivity}，误报率为 {alarm_false}。"
            f"{text}记 A 为{event}。分别求 P(A|D)、P(A)、P(D|A)。")

    def draw(sample, n, target):
        defective = sample.random(n) < float(prevalence)
        likelihood = np.where(defective, float(sensitivity), float(alarm_false))
        alarm = sample.random(n) < likelihood
        if not reused:
            alarm &= sample.random(n) < likelihood
        matches = np.count_nonzero(alarm & defective)
        if target == "likelihood":
            return matches, np.count_nonzero(defective)
        if target == "total":
            return np.count_nonzero(alarm), n
        return matches, np.count_nonzero(alarm)

    review = {"case": "reused_alarm", "lab": "bayes", "params": {
        "prior": float(prevalence), "sensitivity": float(sensitivity),
        "false_positive_rate": float(alarm_false), "compare": True}} if reused else None
    return _question("screening", 2, stem, [
        _step("likelihood", "P(A|D)", 1, pos_a, "definition-2.4.1",
              f"{'重复显示只对应一次检测' if reused else '同一缺陷状态下两次检测独立，似然相乘'}，所以 P(A|D)={pos_a}。", "event_independence",
              misconceptions=((sensitivity**(3-exponent), "event_independence"),)),
        _step("total", "P(A)", 2, total, "theorem-2.2.1",
              f"按缺陷状态分组，P(A)=({prevalence})({pos_a})+(1−{prevalence})({pos_b})={total}。", "total_probability",
              misconceptions=((joint, "total_probability"),)),
        _step("posterior", "P(D|A)", points - 3, posterior, "theorem-2.3.1",
              f"以 A 为已知事件，P(D|A)=P(D)P(A|D)/P(A)=({joint})/({total})={posterior}。", "conditional_direction",
              misconceptions=((pos_a, "conditional_direction"),))],
        _verify(rng, f"缺陷品{event}", pos_a, lambda r, n: draw(r, n, "likelihood"), condition_probability=prevalence),
        _verify(rng, event, total, lambda r, n: draw(r, n, "total")),
        _verify(rng, f"{event}的产品有缺陷", posterior, lambda r, n: draw(r, n, "posterior"), condition_probability=total),
        review=review, knowledge="definition-2.4.1" if reused else "definition-2.1.1")


def _discrete_transform(rng, points):
    masses = [rng.randint(1, 3), rng.randint(1, 3)]
    masses.append(8 - sum(masses))
    scale = rng.choice((1, 2, 3))
    center = rng.choice((0, 1))
    values = (-scale, 0, scale)
    transformed = tuple((v - center * scale)**2 for v in values)
    maximum = max(transformed)
    p_max = Rational(sum(weight for z, weight in zip(transformed, masses) if z == maximum), 8)
    p_zero = Rational(sum(weight for z, weight in zip(transformed, masses) if z == 0), 8)

    def draw(sample, n, value):
        picked = sample.choice(values, n, p=np.asarray(masses) / 8)
        return np.count_nonzero((picked - center * scale)**2 == value), n

    stem = (f"X 在 {values[0]}、{values[1]}、{values[2]} 处的概率依次为 {masses[0]}/8、{masses[1]}/8、{masses[2]}/8。"
            f"设 Y=(X−{center * scale})²。求 Y 的最大可能取值 m、P(Y=m) 和 P(Y=0)。")
    return _question("discrete-transform", 3, stem, [
        _step("upper-support", "m", 1, maximum, "transform-one-variable",
              f"逐个变换 X 的取值，所得 Y 值依次为 {transformed[0]}、{transformed[1]}、{transformed[2]}，最大为 {maximum}。", "transform_branches"),
        _step("upper-mass", "P(Y=m)", 2, p_max, "transform-one-variable",
              f"将所有映射到 m={maximum} 的原概率相加，得 {p_max}。", "transform_branches"),
        _step("zero-mass", "P(Y=0)", points - 3, p_zero, "transform-one-variable",
              f"只有 X={center * scale} 时 Y=0，因此概率为 {p_zero}。", "transform_branches")],
        _verify(rng, "变换后取到最大值", p_max, lambda r, n: draw(r, n, maximum)),
        _verify(rng, "变换后等于零", p_zero, lambda r, n: draw(r, n, 0)))


def _joint_density(rng, points):
    a = rng.choice((2, 4, 6, 8))
    above = rng.choice((False, True))
    x, y = symbols("x y")
    low, high = (x, a) if above else (0, x)
    density = 1 / integrate(high - low, (x, 0, a))
    marginal = integrate(density, (y, low, high))
    cut = Rational(a, 2)
    band = integrate(marginal, (x, 0, cut))
    event_area = integrate(1, (y, x, cut)) if above else integrate(1, (y, 0, x))
    event_p = density * integrate(event_area, (x, 0, cut))

    def draw(sample, n, kind):
        lo = sample.uniform(0, a, n)
        hi = sample.uniform(0, a, n)
        x_vals, y_vals = (np.minimum(lo, hi), np.maximum(lo, hi)) if above else (np.maximum(lo, hi), np.minimum(lo, hi))
        x_half = x_vals <= float(cut)
        return np.count_nonzero(x_half if kind == "marginal" else x_half & (y_vals <= float(cut))), n

    stem = (f"二维随机变量 (X,Y) 在三角形区域 {'0≤x≤y' if above else '0≤y≤x'}≤{a} 内的联合密度为常数 c，区域外为 0。"
            f"求 c。在 0≤x≤{a} 时把 X 的边缘密度写成 kx+b，并求 P(X≤{cut}) 和 P(X≤{cut},Y≤{cut})。")
    slope, intercept = marginal.coeff(x), marginal.subs(x, 0)
    ref = "joint-density"
    return _question("joint-density", 4, stem, [
        _step("density", "归一化常数 c", 2, density, ref,
              f"三角形面积为 {a}²/2，归一化给 c={density}。", "density_normalization"),
        _step("slope", "边缘密度中 x 的系数", 1, slope, ref,
              f"在固定 x 时，从 y={low} 积分到 y={high} 得 f_X(x)={marginal}。", "joint_region"),
        _step("intercept", "边缘密度的常数项", 1, intercept, ref,
              f"在有效区间内将 f_X(x)={marginal} 展开，常数项为 {intercept}。", "joint_region"),
        _step("marginal-event", f"P(X≤{cut})", 2, band, ref,
              f"把 f_X(x) 从 0 积到 {cut}，得 {band}。", "joint_region"),
        _step("joint-event", f"P(X≤{cut},Y≤{cut})", points - 6, event_p, ref,
              f"两者均不超过 {cut} 的区域是相似的小三角形，概率是面积比 ({cut}/{a})²={event_p}。", "joint_region")],
        _verify(rng, f"X≤{cut}", band, lambda r, n: draw(r, n, "marginal")),
        _verify(rng, f"X 和 Y 都不超过 {cut}", event_p, lambda r, n: draw(r, n, "joint")))


def _limit_theorem(rng, points):
    root = rng.choice((10, 12, 15))
    mean = rng.choice((2, 4))
    n = root**2
    z = rng.choice((-1, 0, 1))
    upper = rng.choice((False, True))
    threshold = mean * (n + z * root)
    table = {value: f"{stats.norm.cdf(value):.4f}" for value in (-1, 0, 1)}
    provided = table[z]
    approximate = 1 - Rational(provided) if upper else Rational(provided)
    exact = (stats.gamma.sf if upper else stats.gamma.cdf)(threshold, n, scale=mean)
    sign = ">" if upper else "≤"

    def draw(sample, trials):
        totals = sample.exponential(mean, (trials, n)).sum(axis=1)
        return np.count_nonzero(totals > threshold if upper else totals <= threshold), trials

    stem = (f"{n} 个独立同分布的作业时长 Xᵢ 服从均值为 {mean} 的指数分布，并已知 D(Xᵢ)={mean**2}。令 T 为总时长。"
            f"求 E(T)、T 的标准差，以及阈值 {threshold} 标准化后的值。用中心极限定理近似求 P(T{sign}{threshold})，"
            f"给定 {'、'.join(f'Φ({v})={p}' for v, p in table.items())}，概率写至四位小数。")
    ref = "clt"
    verification = _verify(rng, f"指数样本总时长 T{sign}{threshold}（用 Gamma 分布的精确概率检查抽样）", exact, draw)
    verification.update(approximate_probability=float(approximate))
    return _question("central-limit", 5, stem, [
        _step("mean", "E(T)", 2, Rational(n) * mean, "expectation", f"由期望可加性，E(T)={n}×{mean}={n*mean}。", "expectation"),
        _step("sd", "T 的标准差", 2, Rational(root) * mean, "variance",
              f"独立性使方差相加，T 的标准差为 √{n}×{mean}={root*mean}。", "variance_additivity"),
        _step("standardize", "阈值标准化后的值", 2, Rational(threshold - n * mean, root * mean), ref,
              f"(阈值−E(T))/SD(T)=({threshold}−{n*mean})/{root*mean}={z}。", "standardization"),
        _step("approximation", "概率的正态近似值", points - 6, approximate, ref,
              f"中心极限定理给出近似 {'1−' if upper else ''}Φ({z})={approximate}。", "clt_tail")], verification)


def _estimation(rng, points):
    observed = [rng.randint(1, 3), rng.randint(4, 5), rng.randint(7, 8), rng.randint(9, 10)]
    rng.shuffle(observed)
    n = len(observed)
    mean = Rational(sum(observed), n)
    uniform = rng.choice((True, False))
    if uniform:
        model = "共同分布为 (0,θ] 上的均匀分布，θ>0"
        moment, mle = 2 * mean, Max(*observed)
        coefficient = Rational(1, 2)
        mle_rule = f"当所有观测都在取值范围内时，$L(\\theta)=\\theta^{{-{n}}}$ 随 $\\theta$ 递减。取能包含所有观测的最小上界 ${mle}$。右端点密度为 $1/\\theta$。"
        mean_rule = "E(X)=θ/2"
    else:
        model = "共同密度为 (1/θ)e^(−x/θ)（x≥0，x<0 时为 0），θ>0，且 E(X)=θ"
        coefficient = Rational(1)
        total = sum(observed)
        theta = symbols("theta", positive=True)
        moment = mean
        (mle,) = solve(diff(-n * log(theta) - total / theta, theta), theta)
        mle_rule = f"L(θ)=θ^(−{n})e^(−{total}/θ)，对数似然导数为 ({total}−{n}θ)/θ²，先正后负，所以极大点为 θ={mle}。"
        mean_rule = "E(X)=θ"
    stem = (f"现有一个简单随机样本，观测为 {'、'.join(map(str, observed))}。{model}。"
            "写出样本均值、总体期望中 θ 的系数、矩估计值，以及似然中 θ 的幂指数与最大似然估计值。"
            + ("定义密度在右端点处为 1/θ。似然的幂指数按支持条件成立时填写。" if uniform else "幂指数指似然中指数因子 e^(−Σxᵢ/θ) 前面的 θ 的幂指数。"))
    return _question("point-estimation", 7, stem, [
        _step("sample-mean", "样本均值", 2, mean, "definition-6.4.2", f"样本均值为 {sum(observed)}/{n}={mean}。", "sample_mean"),
        _step("moment-coefficient", "E(X) 中 θ 的系数", 1, coefficient, "moment-estimation", mean_rule + "。", "moment_equation"),
        _step("moment", "θ 的矩估计值", 2, mean / coefficient, "moment-estimation",
              f"令 E(X)=X̄，由 {mean_rule} 得 θ={moment}。", "moment_equation"),
        _step("likelihood-power", "似然中 θ 的幂指数", 2, -n, "maximum-likelihood", mle_rule, "likelihood"),
        _step("mle", "θ 的最大似然估计值", points - 7, mle, "maximum-likelihood", mle_rule, "likelihood")])


def _confidence_interval(rng, points):
    root = rng.choice((2, 3, 4, 5))
    n, center = root**2, rng.randint(12, 22)
    scale = rng.choice((root, root * 2))
    known = rng.choice((True, False))
    alpha = rng.choice((0.05, 0.1))
    normal_cutoff = f"{stats.norm.isf(alpha/2):.3f}"
    t_cutoff = f"{stats.t.isf(alpha/2, n-1):.3f}"
    cutoff = normal_cutoff if known else t_cutoff
    stderr = Rational(scale, root)
    margin = Rational(cutoff) * stderr
    lower, upper = Rational(center) - margin, Rational(center) + margin
    ref = "mean-ci-known-variance" if known else "mean-ci-unknown-variance"
    stem = (f"从正态总体取容量为 {n} 的简单随机样本，X̄={center}。"
            f"{'总体标准差 σ=' if known else '总体方差未知，样本标准差 S='}{scale}。求总体均值的 {(1-alpha)*100:g}% 双侧等尾置信区间。"
            f"给定上侧 {alpha / 2:g} 分位数，标准正态为 {normal_cutoff}，t({n-1}) 为 {t_cutoff}。按所给分位数计算。")

    def draw(sample, trials):
        normal = sample.normal(size=(trials, n))
        divisor = 1 if known else normal.std(axis=1, ddof=1)
        return np.count_nonzero(np.abs(root * normal.mean(axis=1) / divisor) <= float(cutoff)), trials

    mass = (stats.norm.cdf(float(cutoff)) if known else stats.t.cdf(float(cutoff), n-1)) * 2 - 1
    return _question("confidence-interval", 7, stem, [
        _step("pivot", "选用枢轴分布", 2, "z" if known else "t", ref,
              f"{'总体标准差已知，标准化后是标准正态' if known else '总体方差未知，用样本方差作估计，枢轴量服从 t(n−1)'}。",
              "unknown_variance_z", choices=(("z", "标准正态分布"), ("t", "t 分布")),
              misconceptions=(("t" if known else "z", "unknown_variance_z"),)),
        _step("stderr", "标准误", 2, stderr, ref, f"标准误取 {'σ' if known else 'S'}/√n={scale}/{root}={stderr}。", "standardization"),
        _step("margin", "半宽", 2, margin, ref, f"半宽为 {cutoff}×{stderr}={margin}。", "interval_margin"),
        _step("lower", "置信区间下端点", 2, lower, ref, f"下端点为 {center}−{margin}={lower}。", "interval_bounds"),
        _step("upper", "置信区间上端点", points - 8, upper, ref, f"上端点为 {center}+{margin}={upper}。", "interval_bounds")],
        _verify(rng, "由给定分位数构造的区间覆盖总体均值", mass, draw),
        review={"lab": "ci-coverage", "params": {
            "n": n, "confidence": 1-alpha, "variance_known": known, "counterfactual": "none" if known else "z"
        } | ({"sigma": scale} if known else {})})


def _numeric_statistics(rng, points):
    center = rng.randint(3, 12)
    spacing = rng.choice((1, 2, 3))
    values = (center - spacing, center, center + spacing)
    sample_mean = Rational(sum(values), len(values))
    squares = sum((value - sample_mean)**2 for value in values)
    denominator = len(values) - 1
    ref = "definition-6.4.2"
    return _question("sample-statistics", 6,
                     f"总体均值未知，三个独立样本观测为 {values[0]}、{values[1]}、{values[2]}。求样本均值与教材定义的样本方差，写出离差平方和。", [
        _step("mean", "样本均值", 1, sample_mean, ref, f"算术平均得 {sample_mean}。", "sample_mean"),
        _step("sum-of-squares", "离差平方和", 1, squares, ref,
              f"三个离差依次是 −{spacing}、0、{spacing}，平方法求和得 {squares}。", "sample_variance_n"),
        _step("variance", "样本方差", points - 2, squares / denominator, ref,
              f"用 n−1={denominator} 作分母，S²={squares}/{denominator}={squares / denominator}。", "sample_variance_n",
              misconceptions=((squares / len(values), "sample_variance_n"),))],
        review={"case": "sample_variance"})


def generate_exam(seed):
    """Select hand-calculable questions using the reference paper's verified structure."""
    rng = Random(seed)
    profile, chapters = _blueprint()
    emphasis = {"chapter-7": (_estimation, _confidence_interval), "chapter-4": (_joint_density,),
                "chapter-5": (_limit_theorem,)}
    # Place the main chapters in the largest written slots while retaining the paper's original order.
    lead = [f for row in chapters[:3] for f in emphasis[row["id"]]]
    written = [None] * len(profile["written"])
    ranked_slots = sorted(range(len(written)), key=lambda index: -profile["written"][index])
    for index, template in zip(ranked_slots, [*lead, _screening, _discrete_transform, _numeric_statistics], strict=True):
        written[index] = template
    templates = {
        "fill": [_union, _sampling, _linear_expectation, _marginal_mass, _sample_variance],
        "choice": [_alarm_choice, _transformed_uniform, _extrema, _convolution, _pivot_choice],
        "written": written,
    }
    result = []
    references = set()
    for kind, title in (("fill", "填空题"), ("choice", "选择题"), ("written", "解答题")):
        if kind != "written":
            rng.shuffle(templates[kind])
        for make_question, points in zip(templates[kind], profile[kind], strict=True):
            for trial in range(1, MAX_CANDIDATES + 1):
                question = make_question(rng, points)
                if all(check["badge"] == SUCCESS for check in question["verification"]):
                    break
            else:
                raise ValueError(f"模拟卷候选题 {make_question.__name__} 未通过独立抽样校验。")
            if question["max_points"] != points or any(step["points"] <= 0 for step in question["steps"]):
                raise ValueError(f"模拟卷第 {len(result)+1} 题计分结构无效。")
            number = len(result) + 1
            question.update(id=f"q{number}", template_id=question["id"], kind=kind, title=title,
                            number=number, verification_candidates=trial)
            references.update(step["reference_id"] for step in question["steps"])
            references.add(question["knowledge_id"])
            result.append(question)
    for reference in references:
        if get_item(reference) is None:
            raise ValueError(f"模拟卷引用未核对教材条目 {reference}。")
    counts = Counter()
    for question in result:
        counts[question["chapter_id"]] += question["max_points"]
    if [c for c, _ in counts.most_common(3)] != [row["id"] for row in chapters[:3]]:
        raise ValueError("模拟卷章节分值排序与蓝图重点不一致。")
    return result
