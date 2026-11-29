"""Reviewed-in-code teaching templates and independent, deterministic scoring."""

import re
from fractions import Fraction

from scipy.stats import norm, t
from sympy import Rational, binomial

CASES = {
    "bayes_2_3_2": {
        "chain": 1, "knowledge_id": "definition-2.1.1",
        "keyword": "例 2.3.2", "reference": "example-2.3.2", "variant": "alarm-reuse",
        "context": {"conditional_equal": False},
        "hints": (
            "你要算比例的人群，是所有患病者，还是所有检测阳性者？",
            "检测阳性的人来自哪两种人群？请先列出两种来源。",
            "用全概率公式把 P(阳性) 写成真阳性与假阳性的概率之和。分子是 P(患病)P(阳性 | 患病)。",
            "记患病为 A、阳性为 B。切分 A 和 A 的补事件。将 P(B|A)P(A) 除以两种来源的阳性概率之和。",
        ),
    },
    "reused_alarm": {
        "chain": 1, "knowledge_id": "definition-2.4.1",
        "keyword": "事件的独立性", "reference": "definition-2.4.1", "variant": "alarm-independent",
        "context": {"independent": False},
        "hints": (
            "如果第一次报警，第二块屏幕还可能显示不报警吗？",
            "比较两个报警事件的交集和第一次报警。再用条件概率定义。",
            "写出 B₂=B₁，所以 B₁∩B₂=B₁。贝叶斯公式的条件事件可直接化简。",
            "每种产品状态下，两个报警的条件概率乘积不能代替交集。重复显示提供的是同一条证据，后验等于只观察第一次报警的后验。",
        ),
    },
    "sample_variance": {
        "chain": 2, "knowledge_id": "definition-6.4.2",
        "keyword": "样本方差", "reference": "definition-6.4.2", "variant": "variance-known-mean",
        "context": {"unbiased": True},
        "hints": (
            "离差以样本均值还是以已知的总体均值为中心？",
            "样本均值由同一批观测估计。核对教材对样本方差的定义。",
            "先把离差平方和写成以总体均值为中心的平方和，再减去 n 倍样本均值误差的平方。",
            "取期望后，离差平方和的期望为 (n−1)σ²。以样本均值为中心时，除以 n−1 得无偏估计，除以 n 会偏低。",
        ),
    },
    "ci_7_2_1": {
        "chain": 2, "knowledge_id": "mean-ci-known-variance",
        "keyword": "例 7.2.1", "reference": "example-7.2.1", "variant": "mean-ci-unknown",
        "context": {"variance_known": True, "population_normal": True},
        "hints": (
            "题目给的是总体标准差，还是从这批样本算出来的标准差？",
            "用已知总体标准差标准化样本均值，枢轴量服从标准正态分布。",
            "在标准正态分布的中心区域各留下 α/2 的尾概率，再将不等式解回 μ。",
            "标准误为 σ/√n。用标准正态的上侧 α/2 分位数乘以标准误，再在样本均值两侧加减。",
        ),
    },
    "ci_7_2_2": {
        "chain": 2, "knowledge_id": "mean-ci-unknown-variance",
        "keyword": "例 7.2.2", "reference": "example-7.2.2", "variant": "mean-ci-known",
        "context": {"variance_known": False, "population_normal": True, "sample_size": 8},
        "hints": (
            "标准化时，分母里用的是已知的 σ，还是由这组样本算出的 S？",
            "正态总体方差未知时，用样本标准差构造 t 枢轴量。样本方差的分母为 n−1。",
            "写出 T=(X̄−μ)/(S/√n)。查自由度 n−1 的双侧区间所需分位数。",
            "由 P(−t<T<t)=1−α 解出 μ 的区间。端点等于样本均值加减 t 分位数与 S/√n 的乘积。",
        ),
    },
    "sampling_distribution": {
        "chain": 3, "knowledge_id": "distribution-hypergeometric", "keyword": "超几何分布",
        "reference": "distribution-hypergeometric", "variant": "sampling-with-replacement",
        "context": {"replace": False},
        "hints": (
            "第一次抽到红球后，袋里还剩几个球、几个红球？",
            "检查连续三次抽取是否独立，再选二项或超几何模型。",
            "用组合数分别数出选 2 个红球和 1 个白球的方式，再除以从所有球中任取 3 个的方式数。",
            "无放回时等可能的是无序的三球组合。用 $\\binom{K}{k}\\binom{N-K}{n-k}/\\binom{N}{n}$ 求恰好抽到 $k$ 个红球的概率。",
        ),
    },
    "square_transform": {
        "chain": 3, "knowledge_id": "transform-square", "keyword": "随机变量函数的分布",
        "reference": "transform-square", "variant": "square-one-branch",
        "context": {"transform": "square", "support": "both", "required_branches": 2},
        "hints": (
            "同一个正的 y，对应哪些 x 满足 $x^2=y$？",
            "先把 $Y\\le y$ 改写成 $X$ 落入的区间。",
            "当 $y>0$ 时写成 $-\\sqrt y\\le X\\le\\sqrt y$，再用分布函数求差。",
            "对 $F_X(\\sqrt y)-F_X(-\\sqrt y)$ 求导，得到两支密度之和。每支都乘其逆函数导数的绝对值 $1/(2\\sqrt y)$。",
        ),
    },
    "exponential_extrema": {
        "chain": 3, "knowledge_id": "extrema-independent", "keyword": "最大值 最小值",
        "reference": "extrema-independent", "variant": "max-replaces-min",
        "context": {"statistic": "min", "independent": True},
        "hints": (
            "最小值超过门限，需要几个变量同时超过门限？",
            "先写最小值的生存事件，再把独立事件交集化成乘积。",
            "写出 $P(\\min_iX_i>x)=\\prod_iP(X_i>x)$。指数寿命的单项生存概率为 $e^{-\\lambda x}$。",
            "独立同率指数寿命的最小值生存概率为 $e^{-n\\lambda x}$。最大值则先写分布函数 $P(\\max_iX_i\\le x)=\\prod_iP(X_i\\le x)$。",
        ),
    },
    "normal_mean_test": {
        "chain": 4, "knowledge_id": "mean-test-z", "keyword": "正态总体均值的假设检验",
        "reference": "mean-test-z", "variant": "right-tail-mean-test",
        "context": {"alternative": "two-sided", "alpha": .05, "variance_known": True},
        "hints": (
            "备择写的是大于、小于，还是不等于？会使用几个尾部？",
            "在 H₀ 为真时，两个尾部合起来的拒绝概率应是多少？",
            "用 $Z=(\\bar X-\\mu_0)/(\\sigma/\\sqrt n)$。两尾各分配 $\\alpha/2$，解 $P_0(|Z|>c)=\\alpha$。",
            "双侧规则取 $c=z_{\\alpha/2}$，按 $|Z|>c$ 拒绝。双侧 p 值为 $2P_0(Z\\ge |z_{obs}|)$。给定备择下功效为拒绝概率，$\\beta$ 为未拒绝概率。",
        ),
    },
}


def identify_case(problem: str):
    compact = re.sub(r"\s+", "", problem).lower()
    for number, case in (("2.3.2", "bayes_2_3_2"), ("7.2.1", "ci_7_2_1"), ("7.2.2", "ci_7_2_2")):
        reference = rf"例(?:题)?{re.escape(number)}(?![.\d])"
        if re.search(reference, compact):
            remaining = re.sub(reference, "", compact)
            if not re.search(r"\d|改为|改成|改用|修改|翻倍|减半|不变", remaining):
                return case
    return None


def test_hints(parameters):
    known = parameters["sigma_known"]
    direction = parameters["alternative"]
    if known and direction == "two-sided":
        return CASES["normal_mean_test"]["hints"]
    pivot = "Z" if known else "T"
    scale = r"\sigma" if known else "S"
    law = "标准正态" if known else "自由度 n−1 的中心 t 分布"
    probability, event = {
        "two-sided": (r"\alpha/2", rf"|{pivot}|>c"),
        "greater": (r"\alpha", rf"{pivot}>c"),
        "less": (r"\alpha", rf"{pivot}<-c"),
    }[direction]
    return (
        CASES["normal_mean_test"]["hints"][0],
        (CASES["normal_mean_test"]["hints"][1] if direction == "two-sided"
         else f"用 {pivot} 枢轴量。在 H₀ 边界下使用{law}，再根据备择方向分配尾概率。"),
        rf"令 ${pivot}=(\bar X-\mu_0)/({scale}/\sqrt n)$，其在 H₀ 边界下服从{law}。"
        rf"取上侧 ${probability}$ 分位数 c，写出拒绝事件 ${event}$。",
        rf"按 ${event}$ 拒绝 H₀。p 值取 H₀ 下与观测值同样极端或更极端的概率，方向和拒绝域一致。给定备择点下，功效是拒绝概率。",
    )


def case_hints(case, parameters):
    if case == "normal_mean_test":
        return test_hints(parameters)
    if case == "sampling_distribution" and parameters["replace"]:
        return ("取完放回并混匀后，下一次的总体组成变了吗？",
                "每次结果相互独立且命中率相同，使用二项分布。",
                "设命中率为 $p=K/N$，按命中的位置选取 $k$ 次，再写一次指定顺序的概率。",
                "把独立试验的指定顺序概率乘组合数，得到 $\\binom{n}{k}p^k(1-p)^{n-k}$。")
    if case == "exponential_extrema" and parameters["statistic"] == "max":
        return ("最大值不超过门限，需要几个分量同时不超过门限？",
                "先写最大值不超过门限的交集事件，再核对独立性。",
                "把各分量分布函数相乘，写出最大值的分布函数。",
                "独立同率指数寿命的最大值生存概率为 $1-(1-e^{-\\lambda x})^n$。")
    return CASES[case]["hints"]


def variant_definition(variant_id: str):
    if variant_id in {"sampling-with-replacement", "sampling-without-replacement"}:
        replace = variant_id == "sampling-with-replacement"
        n, k, p = 3, 2, Rational(1, 2)
        condition = "每次取后放回并混匀" if replace else "依次抽取且每次都不放回"
        probability = binomial(n, k) * p**k * (1-p)**(n-k) if replace else binomial(3, 2) * binomial(3, 1) / binomial(6, 3)
        return {
            "id": variant_id,
            "prompt": f"另一个袋中有 3 个红球、3 个白球。随机取 3 次，每次取一球并记下颜色，{condition}。选择红球次数的模型，求恰好抽到 2 次红球的概率。",
            "changed_condition": condition + "。",
            "fields": [
                {"id": "model", "label": "红球次数的模型", "choices": {"binomial": "二项分布", "hypergeom": "超几何分布"}},
                {"id": "probability", "label": "恰好 2 次红球的概率", "type": "number"},
            ],
        }, {"model": "binomial" if replace else "hypergeom", "probability": probability}

    if variant_id == "square-one-branch":
        return {
            "id": variant_id,
            "prompt": "若 X 在 [0,2] 上均匀分布，令 Y=X²。求 y=1 处 Y 的概率密度，写出对密度有贡献的逆分支个数。",
            "changed_condition": "X 的支持限制在非负半轴。",
            "fields": [
                {"id": "branches", "label": "有效逆分支个数", "type": "number"},
                {"id": "density", "label": "y=1 处的密度", "type": "number"},
            ],
        }, {"branches": 1, "density": Rational(1, 2) * Rational(1, 2)}

    if variant_id in {"max-replaces-min", "min-replaces-max"}:
        is_max = variant_id == "max-replaces-min"
        target = "最大值" if is_max else "最小值"
        return {
            "id": variant_id,
            "prompt": f"两个独立部件寿命分别为 X₁、X₂，且 P(X₁≤1)=P(X₂≤1)=1/2。用两个寿命的{target}作为系统寿命。判断寿命不超过 1 时两个事件怎样组合，并求概率。",
            "changed_condition": f"系统寿命改为两个寿命的{target}。",
            "fields": [
                {"id": "event", "label": "两个事件的组合", "choices": {"intersection": "同时不超过 1", "union": "至少一个不超过 1"}},
                {"id": "probability", "label": "系统寿命不超过 1 的概率", "type": "number"},
            ],
        }, {"event": "intersection" if is_max else "union", "probability": Rational(1 if is_max else 3, 4)}

    if variant_id in {"right-tail-mean-test", "right-tail-t-test", "two-tail-mean-test", "two-tail-t-test"}:
        known = variant_id.endswith("mean-test")
        two_sided = variant_id.startswith("two-tail")
        observed = Rational(9, 5) if known else Rational(2)
        distribution = norm if known else t(15)
        pivot = "Z" if known else "T"
        law = "Φ" if known else "Fₜ₍₁₅₎"
        cutoff = "z" if known else "t(15)"
        assumptions = "某正态总体标准差已知。" if known else "某正态总体标准差未知。样本量为 16。"
        cdf = round(float(distribution.cdf(float(observed))), 4)
        one_critical = round(float(distribution.isf(.05)), 3)
        two_critical = round(float(distribution.isf(.025)), 3)
        critical = two_critical if two_sided else one_critical
        direction = "μ≠10" if two_sided else "μ>10"
        return {
            "id": variant_id,
            "prompt": f"{assumptions}检验 H₀: μ=10 与 H₁: {direction}，显著性水平 0.05，观测统计量 {pivot}={float(observed):g}。给定 {cutoff} 的上侧 0.05 和 0.025 分位数分别为 {one_critical} 和 {two_critical:.3f}，{law}({float(observed):g})={cdf}。求正临界值、p 值并给出是否拒绝 H₀。",
            "changed_condition": "备择改为关心均值向任一方向偏离。" if two_sided else "备择改为仅关心均值增大。",
            "fields": [
                {"id": "critical", "label": "正临界值" if two_sided else "右尾临界值", "type": "number"},
                {"id": "pvalue", "label": "p 值", "type": "number"},
                {"id": "reject", "label": "是否拒绝原假设", "type": "boolean"},
            ],
        }, {"critical": critical, "pvalue": (2 if two_sided else 1) * (1 - Rational(str(cdf))), "reject": bool(observed > Rational(str(critical)))}

    if variant_id == "alarm-reuse":
        return {
            "id": variant_id,
            "prompt": "一台质检设备把第一次报警结果原样复制到第二块屏幕。已知两块屏幕均报警，请写出两次报警的交集与第一次报警的关系，并判断能否相乘两次似然。",
            "changed_condition": "第二块屏幕完全复用第一次结果。",
            "fields": [
                {"id": "relationship", "label": "两次报警的交集", "choices": {"same_event": "等于第一次报警", "new_event": "是另一条联合证据"}},
                {"id": "multiply", "label": "能否将两次似然相乘", "type": "boolean"},
            ],
        }, {"relationship": "same_event", "multiply": False}

    if variant_id == "alarm-independent":
        return {
            "id": variant_id,
            "prompt": "换用两台质检设备。给定产品为次品或合格品后，两台设备各自的报警结果相互独立。已知两台都报警，请判断在给定产品状态下，联合似然能否写为两台设备各自似然的乘积。",
            "changed_condition": "改为给定产品状态后独立测量。",
            "fields": [
                {"id": "condition", "label": "在哪个条件下相乘", "choices": {"given_status": "给定产品状态", "unconditional": "直接使用无条件报警率"}},
                {"id": "multiply", "label": "给定状态后能否相乘两次似然", "type": "boolean"},
            ],
        }, {"condition": "given_status", "multiply": True}

    if variant_id == "variance-known-mean":
        return {
            "id": variant_id,
            "prompt": "设总体均值 μ 已知，来自同一总体的 n 个独立观测有有限方差。用关于已知 μ 的离差平方和无偏估计总体方差，该除以 n 还是 n−1？确认所用中心。",
            "changed_condition": "总体均值已知，直接以 μ 为中心。",
            "fields": [
                {"id": "known_mean", "label": "是否以已知总体均值为中心", "type": "boolean"},
                {"id": "method", "label": "分母", "choices": {"n": "n", "n-1": "n−1"}},
            ],
        }, {"known_mean": True, "method": "n"}

    if variant_id not in {"mean-ci-known", "mean-ci-unknown"}:
        raise ValueError("未知变式。")

    known = variant_id == "mean-ci-known"
    critical = round(norm.isf(.025), 2) if known else round(t.isf(.025, 3), 3)
    # Given n=4 and standard deviation=2, the standard error is exactly 1.
    margin = Rational(str(critical))
    answers = {"method": "z" if known else "t", "lower": float(12 - margin), "upper": float(12 + margin)}
    fields = [
        {"id": "method", "label": "所用枢轴量", "choices": {"z": "标准正态", "t": "t"}},
        {"id": "lower", "label": "区间下限", "type": "number"},
        {"id": "upper", "label": "区间上限", "type": "number"},
    ]
    if not known:
        answers["df"] = 3
        fields.insert(1, {"id": "df", "label": "自由度", "type": "number"})
    deviation = "总体标准差 σ=2 已知" if known else "总体方差未知，样本标准差 S=2"
    return {
        "id": variant_id,
        "prompt": f"单个正态总体的随机样本有 n=4，样本均值为 12，{deviation}。求总体均值的 95% 双侧置信区间。给定标准正态上侧 0.025 分位数为 {round(norm.isf(.025), 2)}，t(3) 上侧 0.025 分位数为 {round(t.isf(.025, 3), 3)}。请给出所用枢轴量和端点。",
        "changed_condition": deviation + "。",
        "fields": fields,
    }, answers


def public_variant(case: str, sigma_known: bool = True, replace: bool = False, statistic: str = "min", alternative: str = "two-sided"):
    variant = CASES[case]["variant"]
    if case == "sampling_distribution" and replace:
        variant = "sampling-without-replacement"
    elif case == "exponential_extrema" and statistic == "max":
        variant = "min-replaces-max"
    elif case == "normal_mean_test":
        tail = "right" if alternative == "two-sided" else "two"
        variant = f"{tail}-tail-{'mean' if sigma_known else 't'}-test"
    return variant_definition(variant)[0]


def grade_variant(variant_id: str, answers: dict):
    variant, expected = variant_definition(variant_id)
    fields = {field["id"]: field for field in variant["fields"]}
    steps = []
    for key, answer in expected.items():
        supplied = answers.get(key)
        if supplied is None:
            correct = None
        elif type(answer) is bool:
            correct = supplied == answer if type(supplied) is bool else None
        elif isinstance(answer, (int, float, Rational)):
            value = str(supplied).strip()
            if len(value) > 48 or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?", value):
                correct = None
            else:
                try:
                    correct = abs(Fraction(value) - Fraction(str(answer))) <= Fraction("0.000001")
                except (ValueError, ZeroDivisionError):
                    correct = None
        else:
            value = supplied.strip().lower() if isinstance(supplied, str) else None
            correct = value == answer if value in fields[key]["choices"] else None
        steps.append({"id": key, "correct": correct, "expected": str(answer) if isinstance(answer, Rational) else answer})

    return {
        "correct": None if any(step["correct"] is None for step in steps) else all(step["correct"] for step in steps),
        "step_results": steps,
    }
