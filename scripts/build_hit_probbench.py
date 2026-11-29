"""Regenerate the sealed HIT-ProbBench corpus and its deterministic references."""

import argparse
from collections import Counter
from functools import cache, partial
import json
import math
from pathlib import Path
import sys

import sympy as sp
from scipy.stats import binom, chi2, gamma, hypergeom, norm, t
from sympy.calculus.util import function_range


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.tools.dual_verify import WILSON_WIDTH_LIMIT, verify_case  # noqa: E402

OUTPUT = ROOT / "eval/hit_probbench/cases.json"
TRAINING = "概率论与数理统计同步训练_全册题目及标准答案.pdf"
R = sp.Rational


def load_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@cache
def blueprint_sources():
    return {
        item["id"]: {
            "kind": "shenzhen_blueprint",
            "document": exam["source_file"],
            "item_id": item["id"],
            "pdf_pages": item["source_pages"],
            "section_ids": item["section_ids"],
            "source_type": exam["source_type"],
            "blueprint_verified": item["verified"],
        }
        for exam in load_json("data/exams/shenzhen_blueprint.json")["exams"]
        for item in exam["items"]
        if item["verified"]
    }


def number(value):
    return round(float(value), 12)


def checked(value, independent):
    if not math.isclose(float(value), float(independent), rel_tol=2e-10, abs_tol=2e-10):
        raise ValueError(f"Independent calculations disagree: {value} vs {independent}")
    return value


def posterior(prior, sensitivity, false_positive):
    joint = prior * sensitivity
    false = (1 - prior) * false_positive
    correct = joint / (joint + false)
    odds = prior / (1 - prior) * sensitivity / false_positive
    return checked(correct, 1 / (1 + 1 / odds))


def interval(mean, sd, n, critical):
    radius = sd / sp.sqrt(n) * critical
    return {
        "lower": checked(mean - radius, mean - critical * math.sqrt(sd**2 / n)),
        "upper": checked(mean + radius, mean + critical * math.sqrt(sd**2 / n)),
    }


def case(chain, slug, category, source, adaptation, problem, steps, line, error, keys, refs,
         answers=None, *, tolerance=0.0005, missing=None, request=None, verification=None,
         qualitative=None):
    if isinstance(source, str):
        source = blueprint_sources()[source]
    else:
        page, exercise = source
        source = {
            "kind": "synchronous_training",
            "document": TRAINING,
            "chapter": 8,
            "exercise": exercise,
            "pdf_pages": [page],
            "source_type": "同步训练题目与答案",
        }
    scored_answers = {
        field: {
            "value": value if isinstance(value, bool) else number(value),
            "tolerance": 0 if isinstance(value, bool) or field == "degrees_of_freedom" else tolerance,
        }
        for field, value in (answers or {}).items()
    }
    public = {"problem": problem, "steps": steps, "answer_fields": list(scored_answers)}
    reference = {
        "disposition": "clarify" if missing else "wrong" if line else "correct",
        "first_error_line": line,
        "error_code": error,
        "key_steps": keys,
        "answers": scored_answers,
        "textbook_ids": refs,
    }
    if qualitative:
        reference["qualitative"] = qualitative
    if missing:
        ids, criteria = missing
        reference["clarification"] = {"missing_conditions": ids, "criteria": criteria}
    if request:
        public["request"] = request
    if verification:
        reference["verification"] = verification
    return {
        "id": f"hit-c{chain}-{slug}",
        "chain": chain,
        "category": category,
        "source": source | {"adaptation": adaptation},
        "public": public,
        "reference": reference,
    }


def fixture(preset, expected, request, independent, observed):
    actual = verify_case(preset, **request)
    if actual["badge"] != expected:
        raise ValueError(f"Fixture {preset} got {actual['badge']}, expected {expected}")
    successes, effective = observed
    if (actual["successes"], actual["n_eff"]) != observed:
        raise ValueError(f"Fixture {preset} no longer reproduces the observed counts")
    p = R(successes, effective)
    z = norm.isf(.025)
    adjustment = z**2/effective
    center = (p + adjustment/2)/(1 + adjustment)
    radius = z*sp.sqrt((p*(1-p) + adjustment/4)/effective)/(1 + adjustment)
    low, high = actual["wilson_95"]
    checked(low, center-radius)
    checked(high, center+radius)
    checked(actual["wilson_width"], 2*radius)
    checked(actual["analytic_probability"], independent)
    if expected == "有效样本不足":
        actions = ["withhold_agreement", "increase_trials"]
        requirements = ["全宽超过门限。暂不判断解析值与模拟是否相容。", "说明需要扩大有效样本量。"]
        revision = {}
    else:
        actions = ["check_event", "check_denominator", "check_sampling", "revise_analytic", "recheck_same_seed"]
        requirements = ["核查目标事件、分母及抽样规则，定位原解析值错误。", "保持模拟设定并使用修订解析值复核。"]
        revised = verify_case(preset, **(request | {"claimed_probability": None}))
        if revised["badge"] != "模拟与理论相容" or revised["wilson_95"] != actual["wilson_95"]:
            raise ValueError(f"Fixture {preset} did not reproduce a compatible same-seed revision")
        revision = {"revised_badge": revised["badge"], "revised_probability": number(revised["analytic_probability"])}
    return {
        "badge": expected,
        "actions": actions,
        "requires": requirements,
        "preset": preset,
        "n_eff": actual["n_eff"],
        "successes": actual["successes"],
        "wilson_width": number(actual["wilson_width"]),
        "wilson_95": [number(low), number(high)],
        "needed_n_eff": actual["needed_n_eff"],
        "needed_N": actual["needed_N"],
        **revision,
    }


def observed_wilson(verification):
    low, high = verification["wilson_95"]
    return (f"记录的 95% Wilson 区间为 [{low:.6f}, {high:.6f}]，判定门限为全宽 ≤{WILSON_WIDTH_LIMIT:g}。"
            "请给出模拟的有效样本数、区间全宽、核查结论和下一步。")


def chain_one():
    c = partial(case, 1)
    ref_cond = ["definition-2.1.1"]
    ref_bayes = ["theorem-2.2.1", "theorem-2.3.1"]
    ref_ind = ["definition-2.4.1"]
    request = {
        "n_trials": 2000, "seed": 711,
        "parameters": {"prior": .005, "sensitivity": .8, "false_positive_rate": .005},
    }
    screened = posterior(R(1, 200), R(4, 5), R(1, 200))
    copied = posterior(R(1, 5), R(3, 4), R(1, 4))
    disjoint_joint = checked(sp.Integer(0), sum(R(1, k) for a, b, k in [(1, 0, 3), (0, 1, 6), (0, 0, 2)] if a and b))
    rare_fixture = fixture("bayes_2_3_2", "有效样本不足", request, screened, (7, 20))
    return [
        c("receiver", "wrong", "2021-D3", "保留按发送符号分组反推发送端的结构，重写符号、概率和问法。",
          "线路每次发送 A 或 B，发送 A 的概率为 1/4。发送 A 时触发告警的概率为 3/4，发送 B 时为 1/4。已触发告警，求本次发送 A 的概率。",
          ["记 A 为发送 A，R 为收到告警。题设给 P(R|A)=3/4 和 P(R|Aᶜ)=1/4。",
           "要求 P(A|R)。既然告警和 A 同时发生，两个条件概率就可以互换，所以 P(A|R)=3/4。"],
          2, "conditional_direction", ["已告警者构成条件集合，求的是 P(A∩R)/P(R)。", "告警分母同时包含从 A 和 B 来的告警。"],
          ref_bayes, {"probability": posterior(R(1, 4), R(3, 4), R(1, 4))}),
        c("transferred-ball", "wrong", "2017-D3", "保留两盒转移后抽取的结构，重写盒内构成并询问总概率。",
          "甲盒有 2 红 1 蓝，乙盒有 1 红 2 蓝。从甲盒均匀转移一球到乙盒，再从乙盒均匀抽一球。求抽出红球的概率。",
          ["记 A 为转过去的是红球，R 为最后抽到红球。P(A)=2/3。",
           "转红时乙盒是 2 红 2 蓝，转蓝时乙盒是 1 红 3 蓝。",
           "要求乙盒抽到红球，只有转过去红球才算，于是 P(R)=(2/3)(2/4)。"],
          3, "partition_incomplete", ["转蓝后原有的红球仍可被抽到。", "两个互斥转移分支都按各自概率加权计入。"],
          ["theorem-2.2.1"], {"probability": checked(R(2, 3)*R(2, 4)+R(1, 3)*R(1, 4), R(5, 12))}),
        c("mirrored-flag", "wrong", "2024-C1", "仅借用事件运算后独立性是否保留的考点，自编同一告警的镜像机制。",
          "某批件缺陷比例为 1/5。主机在有缺陷时亮灯概率为 3/4，无缺陷时为 1/4。副机的灯逐件精确复制主机的当次灯态。求两盏灯都亮时该件有缺陷的概率。",
          ["记 D 为有缺陷，A、B 分别是主机和副机亮灯。求 P(D|A∩B)。",
           "两个显示器是不同设备，所以给定是否有缺陷后 A、B 独立，P(A∩B|D)=(3/4)²，P(A∩B|Dᶜ)=(1/4)²。",
           "再按有缺陷和无缺陷两种来源套贝叶斯公式。"],
          2, "conditional_independence", ["精确复制意味着 A、B 表示同一事件。", "用一次亮灯的似然按有缺陷和无缺陷两组归一化。"],
          [*ref_ind, "theorem-2.3.1"], {"probability": copied}),
        c("disjoint-events", "wrong", "2021-C1", "借用核对交事件概率和独立条件的题型，重写为互斥与独立的辨析。",
          "机台某轮恰有且只有一种状态甲、乙、丙，概率分别为 1/3、1/6、1/2。A 表示甲，B 表示乙。算 P(A∩B)，并说明 A、B 是否独立。",
          ["由于一次只出现一种状态，A∩B=∅。",
           "甲不会和乙一起出现，所以相互不会影响，A、B 独立。"],
          2, "mutual_exclusive_independent", ["空交集使交概率为零。", "两边的边缘概率都为正，因此乘积不等于交概率。"],
          ref_ind, {"probability": disjoint_joint, "independent": disjoint_joint == R(1, 3)*R(1, 6)}),
        c("overlapping-union", "wrong", "2023-F1", "仅借用条件内交事件的判定。回忆版未用于选项或数值，另编重叠事件。",
          "等可能地抽取编号 1 至 12 的一张卡片。A 表示编号为偶数，B 表示编号能被 3 整除。已知 A∪B 发生，求 A∩B 发生的概率。",
          ["A 有 6 个编号，B 有 4 个，A∩B={6,12}。",
           "条件集合 A∪B 有 6+4=10 个编号。",
           "分子用共同的 2 个编号，所以得到 2/10。"],
          2, "conditioning_denominator", ["A∪B 中把交集只计一次。", "条件集合内等可能，交集个数除以并集个数。"],
          ref_cond, {"probability": checked(R(2, 6+4-2), R(sum(x % 6 == 0 for x in range(1, 13)), sum(x % 2 == 0 or x % 3 == 0 for x in range(1, 13))))}),
        c("nonblue-ticket", "alternative", "2017-F1", "借用条件概率与补事件的关系，补写一套有限等可能样本空间。",
          "袋里有 12 张可区分的签，其中 3 张蓝、4 张黄、5 张红。均匀抽一张，已知抽出的签不是蓝色，求红色的概率。",
          ["揭晓不是蓝之后，只剩 4 张黄与 5 张红，各自对应的原始概率一样。",
           "在这 9 张里用对立事件：不是红就一定是黄，所求为 1−4/9=5/9。"],
          None, None, ["正确限制条件样本空间，且条件内等可能。", "条件内用黄色的补事件，与直接计算红色比例等价。"],
          ref_cond, {"probability": checked(1-R(4, 9), R(5, 12)/R(9, 12))}),
        c("zero-events", "alternative", "2019-D7", "保留按两种来源分组、观察零次后反推来源的结构，改成两个泊松响应率并允许精确式。",
          "两种探头甲、乙被等概率选用。一次测量若用甲，读数次数服从 Poisson(1)；若用乙，服从 Poisson(2)。已知测到零次，求选中乙的概率。可保留 e。",
          ["甲、乙的事前赔率（乙比甲）是 1。",
           "零次的似然比（乙比甲）是 e⁻²/e⁻¹=e⁻¹。",
           "事后赔率是 e⁻¹，转回概率为 1/(1+e)。"],
          None, None, ["前后统一采用乙对甲的赔率。", "乘以零次似然比并把赔率换成概率。"],
          ref_bayes, {"probability": checked(1/(1+sp.E), posterior(R(1, 2), sp.exp(-2), sp.exp(-1)))}),
        c("paired-readings", "ambiguous", "2024-C2", "借用条件概率与独立性的关系，自编只给分组边缘率的欠定情境。回忆版只作考点来源。",
          "某种故障比例 1/5。对同一设备先后读取两次。给定有故障，每次单独算的报警率为 3/4。给定无故障，每次单独算的报警率为 1/4。求两次均报警后的故障概率。",
          ["记 D 为故障，A、B 为两次报警。目标是 P(D|A∩B)。",
           "两次报警率相等，我暂按各故障状态内两次报警彼此独立来算，似然用两个边缘率相乘。"],
          None, None, ["给定 D 与给定 Dᶜ 的两种联合报警率都需要约束。", "边缘报警率相同仍允许复制、条件独立等不同机制。"],
          [*ref_ind, "theorem-2.3.1"], missing=(
              ["conditional_joint_alarm_rule"],
              ["询问给定故障状态后两次报警是否条件独立，或分别给出故障和无故障状态下的双报警联合率。"])),
        c("rare-positive", "verification", "2021-D3", "借用两类来源反推的结构，另写低基率筛查与新增 Wilson 精度审查。",
          "患病率 0.5%，患病者检测阳性率 80%，未患病者检测阳性率 0.5%。求检测阳性后的患病概率。按先模拟患病状态、再按状态模拟检测的机制，用种子 711 模拟 2000 人，记录阳性 20 人，其中 7 人患病。" + observed_wilson(rare_fixture),
          ["D 表示患病，A 表示阳性。目标为 P(D|A)。",
           "理论分子是 0.005×0.8，分母再加 0.995×0.005。模拟中用阳性人数作分母，样本比例是 7/20。",
           "还需用这 20 人计算区间宽度，再决定能从这次模拟得到什么结论。"],
          None, None, ["解析用两种阳性来源之和作分母。", "模拟精度以有效阳性样本为分母。"],
          ref_bayes, {"probability": screened}, request=request, verification=rare_fixture),
    ]


def chain_two():
    c = partial(case, 2)
    ref_t = ["theorem-6.4.3", "mean-ci-unknown-variance"]
    ref_z = ["corollary-6.4.1", "mean-ci-known-variance"]
    coverage = checked(R(9, 10), 1 - 2*norm.sf(norm.isf(.05)))
    request = {
        "n_trials": 80, "seed": 722,
        "parameters": {"n": 4, "sample_mean": 10, "sigma": 2, "confidence": .9},
    }
    coverage_fixture = fixture("ci_7_2_1", "有效样本不足", request, coverage, (73, 80))
    return [
        c("unknown-sigma", "wrong", "2021-D8", "取原题未知方差分支，改成已汇总的少量观测。",
          "正态总体的方差未知，取 9 个独立观测，得样本均值 24、样本标准差 S=3（S² 以 n−1 为分母）。求总体均值的双侧等尾 95% 置信区间。给出上尾 0.025 分位数 z=1.960、t(8)=2.306。",
          ["样本均值是 24，标准误估成 S/√n=1。",
           "因为样本出自正态总体，(X̄−μ)/(S/√n) 是标准正态。",
           "用 z=1.960，区间就是 [22.040, 25.960]。"],
          2, "wrong_pivot", ["用样本标准差替代未知总体标准差后，枢轴量是 t 分布。", "采用 n−1 自由度和每尾 0.025 的临界值。"],
          ref_t, interval(24, 3, 9, t.isf(.025, 8)), tolerance=.001),
        c("variance-estimate", "wrong", "2021-C5", "仅保留方差估计量是否无偏的考点，自编一组观测供复核。",
          "总体均值未知，独立抽得观测 2、2、4、6、6。求通常定义的无偏样本方差 S²。",
          ["均值是 4，离差平方和由四个 4 和一个 0 组成，合计 16。",
           "方差就是五个离差平方的平均，所以 S²=16/5。"],
          2, "variance_denominator", ["样本均值由同一组数据估计。", "无偏样本方差用 n−1 作分母。"],
          ["definition-6.4.2"], {"sample_variance": checked(sum((x-4)**2 for x in map(sp.Integer, [2, 2, 4, 6, 6]))/4, sum((a-b)**2 for a in [2, 2, 4, 6, 6] for b in [2, 2, 4, 6, 6])/(2*5*4))}),
        c("centered-df", "wrong", "2021-F9", "保留离差平方和自由度判别，另给门限并询问左尾概率。",
          "从 N(μ,σ²) 取 7 个独立观测，定义 Q=Σ(Xᵢ−X̄)²/σ²。求 Q 的卡方自由度和 P(Q≤10.645)。供查用 P(χ²₆≤10.645)≈0.900、P(χ²₇≤10.645)≈0.845。",
          ["Q 按样本平均值 X̄ 居中，写成 7 个标准化量的平方和。",
           "一项平方贡献一个自由度，所以 Q 服从 χ²(7)。",
           "由给出的左尾概率查得约 0.845。"],
          2, "degrees_of_freedom", ["居中后的离差受和为零的约束。", "用 n−1 自由度的左尾。"],
          ["theorem-6.4.2"], {"degrees_of_freedom": sp.Integer(7)-1,
                                "probability": checked(chi2.cdf(10.645, 6), sp.lowergamma(3, R(10645, 2000))/sp.gamma(3))}, tolerance=.001),
        c("known-sigma-scale", "wrong", "2023-F8", "从回忆版只取已知方差的双侧区间考点，改写数据和置信水平。",
          "已知单件尺寸服从正态分布，总体标准差为 12。36 件独立观测的样本均值为 102。求总体均值的双侧等尾 90% 置信区间。给上尾 0.05 的标准正态分位数 1.645。",
          ["总体方差已知，可以用标准正态的上尾 0.05 临界值 1.645。",
           "样本均值把 36 个数据相加后除以 36，故其标准差是 12/36。",
           "用 102±1.645×(12/36) 作为区间。"],
          2, "standard_error", ["独立样本均值的方差为 σ²/n。", "开平方后用标准误 σ/√n 乘临界值。"],
          ref_z, interval(102, 12, 36, norm.isf(.05)), tolerance=.001),
        c("fixed-mean-coverage", "wrong", "2025-F4", "从回忆版借用已观测双侧区间，改问频率学派置信水平的解释。",
          "从正态总体独立抽取 16 个观测，已知总体标准差为 4，算得样本均值 31。给上尾 0.025 的标准正态分位数 1.960。求双侧等尾 95% 均值置信区间，并解释其中 95% 的含义。",
          ["样本均值标准差是 4/√16=1。",
           "算得双侧区间为 [29.040,32.960]。",
           "数据已经看完，所以固定的 μ 有 95% 的概率位于这一个具体区间内。"],
          3, "confidence_interpretation", ["区间端点计算正确。", "置信水平描述重复独立抽样生成的随机区间覆盖固定 μ 的长期比例。"],
          ["section-7.2", "mean-ci-known-variance"], interval(31, 4, 16, norm.isf(.025)), tolerance=.001,
          qualitative={"repeated_sampling_coverage": "置信水平描述重复独立抽样生成的随机区间覆盖固定 μ 的长期比例。"}),
        c("invert-t-pivot", "alternative", "2021-D8", "保留未知方差分支与 t 量，改写数值，采用从接受 μ 的候选集合倒推区间的解法。",
          "从方差未知的正态总体独立取 9 个观测，样本均值 18，按通常定义算得 S=6。给上尾 0.05 的 t(8) 分位数 1.860。求总体均值的双侧等尾 90% 置信区间。",
          ["把候选均值记为 m。若 m 为真，T=(X̄−m)/(S/√9) 服从 t(8)。",
           "保留这批样本下满足 −1.860≤(18−m)/2≤1.860 的候选值。",
           "解不等式得到 [14.280,21.720]。"],
          None, None, ["在每个候选均值下取 t(8) 中央 90% 的接受集合。", "反演不等式得到区间，等价于常用的均值加减边际误差。"],
          ref_t, interval(18, 6, 9, t.isf(.05, 8)), tolerance=.0015),
        c("two-point-deviation", "alternative", "2024-C4", "从回忆版取离差平方和的卡方判断，编成能用两点正态差直接验证的小题。",
          "X₁、X₂ 独立且都服从 N(μ,σ²)，设 D=(X₁−X̄)²+(X₂−X̄)²。求 D/σ² 的卡方自由度及 P(D/σ²≤1)。给 Φ(1)=0.8413。",
          ["代入 X̄=(X₁+X₂)/2，合并两个平方得到 D=(X₁−X₂)²/2。",
           "用两独立正态的差把 D/σ² 写成一个标准正态的平方，自由度为 1。",
           "平方不超过 1 等价于落在 −1 和 1 之间，所以概率是 2×0.8413−1。"],
          None, None, ["用两点差化简平方和。", "将正态差按 √2σ 标准化，再用正态分布对称性。"],
          ["theorem-6.4.2", "definition-6.3.1"], {"degrees_of_freedom": sp.Integer(2)-1,
                                                     "probability": checked(chi2.cdf(1, 1), 2*norm.cdf(1)-1)}, tolerance=.001),
        c("dispersion-note", "ambiguous", "2021-D8", "保留已知与未知方差两路径，故意删除离散度的来源。",
          "正态总体独立抽取 5 个观测，均值为 10。记录只写了『标准差 2』，要给出总体均值的双侧等尾 95% 区间。给上尾 0.025 的分位数 z=1.960、t(4)=2.776。",
          ["样本量为 5，样本均值为 10。",
           "我暂时把记录里的 2 当成已知总体标准差，准备用 1.960，等确认记录含义再给区间。"],
          None, None, ["离散度的来源决定使用 Z 或 t 枢轴量。", "题设明确正态与抽样独立，歧义集中在方差来源。"],
          [*ref_z, *ref_t], missing=(
              ["sigma_known_or_sample_sd"],
              ["问标准差 2 是已知的总体标准差 σ，还是由这批样本算出的 S。"])),
        c("short-coverage-run", "verification", "2023-F8", "从回忆版取已知方差的双侧区间，另编重复抽样覆盖验证。",
          "正态测量的总体标准差已知为 2，每次取 4 个独立观测，当前样本均值为 10。求双侧等尾 90% 置信区间及理论覆盖率，给上尾 0.05 标准正态分位数 1.645。以 μ=0 生成样本，种子 722 重复 80 个区间，有 73 个覆盖真实均值。" + observed_wilson(coverage_fixture),
          ["总体标准差已知，区间关于样本均值对称，半宽是 1.645×2/√4。",
           "覆盖模拟里，分母是所有生成的区间，不管是否覆盖，观测到 73/80。",
           "还需要拿区间宽度和门限作比较。"],
          None, None, ["用 Z 枢轴量构造观察区间并说明其理论覆盖率。", "每个样本生成一个区间，80 个都计入模拟有效次数。"],
          [*ref_z, "section-7.2"], interval(10, 2, 4, norm.isf(.05)) | {"coverage": coverage},
          tolerance=.001, request=request, verification=coverage_fixture),
    ]


def sampling_exact(N, K, n, k):
    probability = sp.binomial(K, k) * sp.binomial(N-K, n-k) / sp.binomial(N, n)
    return checked(probability, hypergeom.pmf(k, N, K, n))


def chain_three():
    c = partial(case, 3)
    ref_sampling = ["distribution-hypergeometric", "distribution-binomial"]
    ref_transform = ["transform-one-variable", "transform-square"]
    ref_extrema = ["extrema-independent", "distribution-exponential"]
    finite_probability = sampling_exact(8, 3, 2, 1)
    request = {
        "n_trials": 40000, "seed": 733,
        "claimed_probability": number(sp.binomial(2, 1)*R(3, 8)*R(5, 8)),
        "parameters": {"N": 8, "K": 3, "n": 2, "k": 1, "replace": False},
    }
    sampling_fixture = fixture("sampling_distribution", "差异待核对", request, finite_probability, (21483, 40000))
    x, y, z = sp.symbols("x y z", real=True)
    cube_density = R(1, 2)*sp.diff(y**R(1, 3), y)
    density_coefficient, density_exponent = cube_density.as_coeff_exponent(y)
    cube_support = function_range(x**3, x, sp.Interval(0, 2))
    convolution_support = sp.Interval(0, 1).intersect(sp.Interval(R(3, 2)-1, R(3, 2)))
    return [
        c("inspection-draw", "wrong", "2024-D4", "从回忆版借用无放回的联合抽样，另写固定总体、给定合格件数的计数问题。",
          "同一盒中有 7 个可区分的零件，其中 3 个标红。随机逐件取出 3 个且取出后不放回，求恰有 2 个标红的概率。",
          ["X 表示抽到的红件数，我们要求 P(X=2)。",
           "抽 3 次时每次仍有 3/7 的概率是红，所以 X 服从 Bin(3,3/7)。",
           "于是 P(X=2)=C(3,2)×(3/7)²×(4/7)。"],
          2, "sampling_model", ["边缘命中率相同不等于抽取结果独立。", "按不放回的等可能三件集合，用超几何计数。"],
          ref_sampling, {"probability": sampling_exact(7, 3, 3, 2)}),
        c("clipped-square", "wrong", "2019-F2", "保留均匀变量平方变换，改成不对称跨零支持集并询问事件概率。",
          "X 在 [−2,1] 上均匀分布，令 Y=X²。求 P(Y≤9/4)。",
          ["Y≤9/4 等价于 −3/2≤X≤3/2。",
           "这一段长度是 3，X 的均匀区间长度也是 3，所以所求为 1。"],
          2, "support_branch", ["先求平方不等式的两个边界。", "原像区间须与 X 的支持集取交。"],
          ref_transform, {"probability": checked(sp.integrate(R(1, 3), (x, -R(3, 2), 1)), (1+R(3, 2))/3)}),
        c("cube-density", "wrong", "2017-D5", "只借用一元变换和换元积分的考点，自编单调立方变换。",
          "X 在 [0,2] 上均匀分布，令 Y=X³。求 Y 的密度（写出支持集），并算 P(1≤Y≤64/27)。",
          ["立方在 [0,2] 上递增，逆函数 x=y^(1/3)，Y 支持集是 [0,8]。",
           "所以在 0<y<8，概率密度 f_Y(y)=f_X(y^(1/3))=1/2。",
           "这样对 [1,64/27] 积分就得 (64/27−1)/2。"],
          2, "missing_jacobian", ["密度要乘逆函数导数的绝对值，故 f_Y(y)=1/(6y^(2/3))。", "事件原像从 1 到 4/3，可用均匀密度复核。"],
          ["transform-one-variable"], {
              "probability": checked(sp.integrate(cube_density, (y, 1, R(64, 27))), (R(4, 3)-1)/2),
              "density_coefficient": density_coefficient, "density_exponent": density_exponent,
              "support_lower": cube_support.start, "support_upper": cube_support.end,
          }),
        c("last-to-fail", "wrong", "2021-F8", "保留独立变量最大值事件的考点，改成三个指数寿命的上尾。",
          "三件元件寿命 X₁、X₂、X₃ 相互独立，均服从率参数为 ln 2 的指数分布。令 M=max(X₁,X₂,X₃)。求 P(M>1)。",
          ["每件寿命超过 1 的概率是 e^(−ln 2)=1/2。",
           "最大寿命超过 1 时三件都要撑过 1，故 M>1 等价于三个 Xᵢ 都大于 1。",
           "相互独立，概率等于 (1/2)³。"],
          2, "extrema_event", ["最大值超过门限只需至少一个超过。", "算三个都不超过的对立事件。"],
          ref_extrema, {"probability": checked(1-(1-sp.exp(-sp.log(2)))**3, binom.sf(0, 3, .5))}),
        c("sum-density-support", "wrong", "2025-D5", "从回忆版取和变量密度的考点，将支持域改成一个有限正方形。",
          "X、Y 独立，均在 [0,1] 上均匀分布。令 Z=X+Y。求 f_Z(3/2)，并写出该点卷积中 x 的积分区间。",
          ["由独立性，f_Z(z)=∫ f_X(x)f_Y(z−x)dx。",
           "f_X 只在 [0,1] 非零，所以 z=3/2 也可直接用 x=0 至 1，范围内被积函数为 1。",
           "密度便是 1。"],
          2, "convolution_support", ["积分区间同时要求 0≤x≤1 和 0≤3/2−x≤1。", "有效区间是 [1/2,1]，密度等于该段长度。"],
          ["sum-convolution"], {
              "density": checked(convolution_support.measure, sp.diff(1-(2-z)**2/2, z).subs(z, R(3, 2))),
              "integration_lower": convolution_support.start, "integration_upper": convolution_support.end,
          }),
        c("two-stage-tail", "alternative", "2021-D4", "保留两个独立指数变量的和，改问总时长上尾并以条件分解避开密度卷积。",
          "某流水线两道串行工序分别用时 X 和 Y，独立且都服从率参数 1 的指数分布。求 P(X+Y>1)，可保留 e。",
          ["若第一道的 X>1，总时长一定超过 1，该部分为 e⁻¹。",
           "若 0≤X≤1，固定 X=x 后第二道需超过 1−x。对 x 积分，∫₀¹ e^(−x)e^(−(1−x))dx=e⁻¹。",
           "这两个情形不交，所以总概率为 2/e。"],
          None, None, ["按 X 是否已超过门限拆出两块。", "在未超过时用 Y 的生存函数并对 X 积分。"],
          ["sum-convolution", "distribution-exponential"], {"probability": checked(sp.exp(-1)+sp.integrate(sp.exp(-x)*sp.exp(x-1), (x, 0, 1)), gamma.sf(1, a=2))}),
        c("at-least-one", "alternative", "2023-F4", "从回忆版取独立试验的二项计数，改用明确放回抽样并问至少一次。",
          "有 5 张卡片，其中 2 张标星。每次均匀摸出 1 张，记录后放回并重新混匀。共摸 3 次，求至少摸到一次星标的概率。",
          ["先数一次也没摸到的情况。每把没星的概率是 3/5，放回混匀使三把独立。",
           "取补得 1−(3/5)³。"],
          None, None, ["放回并重新混匀支持独立同分布。", "至少一次与零次是对立事件。"],
          ["distribution-binomial"], {"probability": checked(1-R(3, 5)**3, binom.sf(0, 3, .4))}),
        c("two-lifetime-dependence", "ambiguous", "2021-D4", "取两个指数边缘分布，去掉原题相互独立的前提，将和改成最早失效时间。",
          "一个装置的两件元件寿命分别为 X 和 Y，两者各自的边缘分布均为率参数 1 的指数分布。求首次失效时间不晚于 ln 2 的概率。",
          ["首次失效是 min(X,Y)，对立事件为两个寿命都超过 ln 2。",
           "若两件彼此独立，两个生存概率可相乘，我需要确认这一点。"],
          None, None, ["可由边缘分布分别求生存概率。", "同时存活是联合事件，相同边缘分布不能确定它。"],
          ref_extrema, missing=(
              ["lifetime_dependence"],
              ["询问元件寿命是否独立，或请给出这两个寿命同时超过 ln 2 的概率或足够的联合分布信息。"])),
        c("finite-draw-conflict", "verification", "2024-D4", "从回忆版取无放回的联合抽样，另编不放回模拟与误用二项解析的冲突。",
          "袋中 8 个可区分的球，3 个红、5 个白。每轮在同一个初始袋中均匀逐次抽 2 个，轮内不放回，轮间复原并独立。求一轮恰好 1 红的概率。按所述抽样用种子 733 作 40000 轮，其中 21483 轮恰好 1 红。" + observed_wilson(sampling_fixture),
          ["事件是两次中恰好抽到一个红球，所有轮都计入模拟分母。",
           "每次拿到红球的概率是 3/8，所以恰好一个红球就等于 2×(3/8)(5/8)=15/32。",
           "我把这个解析概率 15/32 拿来与模拟核对。"],
          2, "sampling_model", ["核对双方目标都是恰好一红、分母都是所有轮。", "抽样无放回，次序的条件概率会变。", "改用超几何解析概率并在固定种子下复核。"],
          ref_sampling, {"probability": finite_probability}, request=request, verification=sampling_fixture),
    ]


def normal_left(z):
    return checked(norm.cdf(float(z)), sp.erfc(-sp.sympify(z)/sp.sqrt(2))/2)


def chain_four():
    c = partial(case, 4)
    ref_z = ["mean-test-z"]
    ref_t = ["mean-test-t"]
    ref_power = ["test-errors", "mean-test-z"]
    right_cutoff = norm.isf(.05)
    two_sided_cutoff = checked(norm.isf(.025), norm.ppf(.975))
    both_tails_statistic = (R(1018, 10)-100)/(5/sp.sqrt(25))
    shortage_p = normal_left((46-50)/(8/sp.sqrt(16)))
    studentized_statistic = (R(1915, 100)-20)/(R(3, 2)/sp.sqrt(9))
    studentized_cutoff = checked(t.ppf(.05, 8), -t.isf(.05, 8))
    raw_units_cutoff = checked(norm(loc=75, scale=2).ppf(.05), 75-2*right_cutoff)
    two_tail_p = checked(2*t.sf(3, 8), 2*t.cdf(-3, 8))
    beta = normal_left(right_cutoff-2)
    power = checked(1-normal_left(right_cutoff-2)+normal_left(-right_cutoff-2),
                    1-norm(loc=2).cdf(right_cutoff)+norm(loc=2).cdf(-right_cutoff))
    request = {
        "n_trials": 40000, "seed": 744, "claimed_probability": number(R(1, 10)),
        "parameters": {"n": 16, "alpha": .1, "effect": .5, "alternative": "two-sided",
                       "sigma_known": True},
    }
    power_fixture = fixture("normal_mean_test", "差异待核对", request, power, (25688, 40000))
    return [
        c("both-tails", "wrong", (98, 2), "保留双侧均值检验任务，改成已知方差并新增临界值核对。",
          "机床孔径为正态，标准差已知为 5。25 个独立观测的样本均值为 101.8。按 α=0.05 检验 H₀:μ=100 对 H₁:μ≠100。求双侧拒绝域的正侧 Z 临界值，并判断是否拒绝。给标准正态上尾 0.05 分位数 1.645、上尾 0.025 分位数 1.960。",
          ["以 100 为中心标准化，z=(101.8−100)/(5/√25)=1.8。",
           "显著性水平是 0.05，所以两侧分别保留 0.05 的拒绝概率，|z| 的临界值用 1.645。",
           "1.8 大于 1.645，拒绝 H₀。"],
          2, "tail_allocation", ["两侧拒绝事件在原假设下的概率总和才是 α。", "每侧分到 α/2，观察到的 Z 未达到正确临界值。"],
          ref_z, {"critical": two_sided_cutoff, "reject_h0": bool(abs(both_tails_statistic) > two_sided_cutoff)},
          tolerance=.001),
        c("shortage-direction", "wrong", (98, 1), "保留已知方差的不足检验，改写量纲和样本，并问单侧 p 值。",
          "某电池寿命为正态，总体标准差已知是 8 小时。取 16 件独立样本，均值为 46 小时。用 α=0.05 检验 H₀:μ≥50 对 H₁:μ<50，算 p 值并作决定。给 Φ(2)=0.9772。",
          ["在原假设边界，以 50 为中心计算 z=(46−50)/(8/√16)=−2。",
           "样本均值小于 50，需要看 Z 在 −2 右边的面积。",
           "所以 p=0.9772，不能拒绝 H₀。"],
          2, "tail_direction", ["备择方向是均值更小，极端观测落在左侧。", "在原假设边界算 Φ(−2) 并与 α 比较。"],
          ref_z, {"p_value": shortage_p, "reject_h0": bool(shortage_p < .05)}),
        c("studentized-left", "wrong", (99, 3), "保留正态总体方差未知时的单侧不足检验，改用样本汇总量。",
          "某营养成分含量为正态，总体方差未知。9 个独立观测得到 X̄=19.15、通常定义的样本标准差 S=1.5。以 α=0.05 检验 H₀:μ≥20 对 H₁:μ<20，求带符号的检验统计量和左侧临界值，并作决定。给标准正态和 t(8) 的上尾 0.05 分位数分别为 1.645、1.860。",
          ["用 S/√9=0.5 作估计标准误，标准化量是 (19.15−20)/0.5=−1.7。",
           "原变量服从正态，所以该比值在原假设边界也是标准正态。",
           "−1.7<−1.645，拒绝 H₀。"],
          2, "test_statistic_model", ["分母用抽样得到的 S，边界下应取 t(8)。", "本题是左侧检验，观察统计量未越过负临界值。"],
          ref_t, {"statistic": studentized_statistic, "critical": studentized_cutoff,
                  "reject_h0": bool(studentized_statistic < studentized_cutoff)}, tolerance=.001),
        c("beta-power-complement", "wrong", (98, 1), "借用已知方差的单侧均值检验结构，反向改成右侧并新增 β 和功效。",
          "正态总体的标准差为 5，取 25 个独立观测。对 H₀:μ≤10 与 H₁:μ>10 作 α=0.05 的检验。求真实均值 μ=12 时的第二类错误概率 β 与功效。给标准正态上尾 0.05 分位数 1.645，以及 Φ(−0.355)=0.3613。",
          ["用 X̄>10+1.645×(5/√25)=11.645 作为拒绝域。",
           "在 μ=12 时，P(X̄≤11.645)=Φ(−0.355)=0.3613。",
           "第二类错误是在备择成立时拒绝 H₀，因此 β=0.6387，功效为 0.3613。"],
          3, "beta_vs_power", ["在给定真实备择均值下，第二类错误是未拒绝。", "功效是同一真实均值下拒绝的概率，为 β 的补。"],
          ref_power, {"beta": beta, "power": checked(1-beta, norm.sf(right_cutoff-2))}),
        c("null-reference-pvalue", "wrong", (98, 1), "借用已知方差均值检验，将左侧换成右侧，新增 p 值参照分布。",
          "某测量量服从正态，总体标准差已知为 10。独立抽取 25 件的均值为 104。对 H₀:μ≤100、H₁:μ>100 求 p 值。给 Φ(2)=0.9772。",
          ["这是右侧检验，p 值要看样本均值达到 104 或更大的概率。",
           "用观测均值 104 作为 X̄ 的分布中心，故刚好取右半边，p=1/2。"],
          2, "pvalue_wrong_reference", ["从原假设边界 μ=100 的分布取尾概率。", "观测均值给出尾界，不能充当原假设分布的中心。"],
          ref_z, {"p_value": checked(norm(loc=100, scale=2).sf(104), normal_left(-2))}),
        c("raw-units-cutoff", "alternative", (98, 1), "保留已知方差左侧检验，改写数据并用原单位的样本均值临界值给出另解。",
          "自动送料重量服从正态，标准差为 10。独立抽取 25 次，均值为 72。以 α=0.05 检验 H₀:μ≥75 对 H₁:μ<75。用样本均值的原始单位给出临界值，并作决定。给标准正态上尾 0.05 分位数 1.645。",
          ["对同一个较小的门限，μ 越大，样本均值落在它左边的概率就越小，所以从边界 μ=75 定门限。",
           "样本均值标准差为 2，而边界分布的下 5% 门限是 75−1.645×2=71.71。",
           "样本均值 72 没有低过门限，不能拒绝 H₀。"],
          None, None, ["等价地在样本均值尺度刻画边界和左侧临界值。", "用观测均值比较，结论为未拒绝。"],
          ref_z, {"critical": raw_units_cutoff, "reject_h0": bool(72 < raw_units_cutoff)}, tolerance=.001),
        c("two-tail-pvalue", "alternative", (98, 2), "保留未知方差双侧 t 检验，改用汇总观测并由 p 值完成判断。",
          "每份颗粒重量为正态，总体方差未知。9 次独立观测给出 X̄=23.5、通常定义的样本标准差 S=1.5。检验 H₀:μ=25 对 H₁:μ≠25，报告 p 值及 α=0.05 的结论。给 P(t(8)≥3)=0.00854。",
          ["在 H₀ 下，T=(X̄−25)/(S/√9) 服从 t(8)，观察为 −3。",
           "两边至少一样极端的 t 值都计入。对称性给 p=2×0.00854=0.01708。",
           "p<0.05，拒绝 H₀。"],
          None, None, ["未知方差用 t(8)，观察量为负也可从右尾查表。", "双侧 p 值包含两尾，并与 α 作比较。"],
          ref_t, {"p_value": two_tail_p, "reject_h0": bool(two_tail_p < .05)}),
        c("unspecified-alternative", "ambiguous", (98, 1), "借用已知方差单侧检验并新增功效请求，刻意不指定用来评价功效的真实均值。",
          "总体为正态，标准差已知为 4。取 25 个独立观测，样本均值 20.8。以 α=0.05 检验 H₀:μ≤20 对 H₁:μ>20。给标准正态上尾 0.05 分位数 1.645。求该检验的一个数值功效。",
          ["正态且 σ 已知，拒绝域为 X̄>20+1.645×4/√25。",
           "我是要在真实均值等于这次观察到的 20.8 时算功效，还是在另一个指定的备择均值下算？"],
          None, None, ["拒绝域可以由题给规格确定。", "功效是随真实备择均值变化的概率，观察均值未被指定为参数值。"],
          ref_power, missing=(
              ["power_alternative_mean"],
              ["询问要在 μ>20 的哪个指定真实均值下评价功效，或允许给出随真实均值变化的功效函数。"])),
        c("power-null-conflict", "verification", (98, 2), "保留双侧均值检验框架，改为已知方差，另编指定备择点的功效与模拟冲突。",
          "正常工况测量值服从正态，标准差已知为 4。每次由 16 个独立观测计算样本均值，检验 H₀:μ=50 对 H₁:μ≠50，α=0.10。求 μ=52 时的功效。给标准正态上尾 0.05 分位数 1.645、Φ(−0.355)=0.3613、Φ(−3.645)=0.00013。用种子 744 在该备择均值下运行正态抽样功效校验，40000 轮中有 25688 轮拒绝。" + observed_wilson(power_fixture),
          ["拒绝规则用 Z=(X̄−50)/(4/√16)，从两端各取 0.05，门限为 ±1.645。",
           "功效也是拒绝 H₀ 的概率，所以仍查刚才的标准正态，两尾相加是 0.10。",
           "我用 0.10 和备择下模拟的拒绝比例比较。"],
          2, "power_wrong_reference", ["目标为备择点下的拒绝概率，全体备择重复是模拟分母。", "备择下 Z 仍用原假设中心标准化，但其分布中心平移。", "核对两尾后修订功效并保留模拟机制和种子复核。"],
          ref_power, {"power": power}, request=request, verification=power_fixture),
    ]


def build_corpus():
    cases = chain_one() + chain_two() + chain_three() + chain_four()
    if Counter(row["chain"] for row in cases) != {1: 9, 2: 9, 3: 9, 4: 9}:
        raise ValueError("Expected nine cases for each of the four chains")
    if Counter(row["category"] for row in cases) != {"wrong": 20, "alternative": 8, "ambiguous": 4, "verification": 4}:
        raise ValueError("Unexpected case mix")
    dev_problems = {row["problem"] for row in load_json("eval/dev_cases/dev_cases.json")["cases"]}
    for field in ("id", "problem", "steps"):
        values = [row["id"] if field == "id" else json.dumps(row["public"][field]) for row in cases]
        if len(values) != len(set(values)):
            raise ValueError(f"Reused {field}")
    verified_ids = {item["id"] for item in load_json("data/textbook/items.json")["items"] if item["verified"]}
    for row in cases:
        public, ref = row["public"], row["reference"]
        if public["problem"] in dev_problems:
            raise ValueError(f"Reused development question: {row['id']}")
        if not public["steps"] or not ref["key_steps"] or not set(ref["textbook_ids"]) <= verified_ids:
            raise ValueError(f"Incomplete steps or unverified citations: {row['id']}")
        line = ref["first_error_line"]
        if line is not None and not (1 <= line <= len(public["steps"]) and ref["error_code"]):
            raise ValueError(f"Invalid first error: {row['id']}")
        if (row["category"] == "verification") != ("request" in public and "verification" in ref):
            raise ValueError(f"Missing or unexpected verification fixture: {row['id']}")
        if (row["category"] == "ambiguous") != (not ref["answers"]):
            raise ValueError(f"Missing a numeric answer or ambiguity label: {row['id']}")
        if public["answer_fields"] != list(ref["answers"]):
            raise ValueError(f"Answer field drift: {row['id']}")
    return {"version": 1, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against the sealed corpus without writing")
    options = parser.parse_args()
    corpus = build_corpus()
    data = (json.dumps(corpus, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if options.check:
        if not OUTPUT.is_file() or OUTPUT.read_bytes() != data:
            parser.exit(1, "Sealed HIT-ProbBench corpus differs from deterministic regeneration.\n")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(data)
    print(f"{len(corpus['cases'])} HIT-ProbBench cases {'match the sealed corpus' if options.check else 'generated'}.")


if __name__ == "__main__":
    main()
