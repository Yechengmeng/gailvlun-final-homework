"""CSV diagnostics and classical inference with NumPy and SciPy."""

import csv
from io import StringIO
from math import ceil, isfinite, sqrt
from typing import NamedTuple

import numpy as np
from pydantic import Field, FiniteFloat, StrictBool
from scipy import stats

from backend.tools.stats_compass import CompassRequest, decide, direction_rule, normalized_steps, parameter_name


MAX_BYTES = 1_000_000
MAX_ROWS = 5_000
SMALL_SAMPLE = 30


class CSVRequest(CompassRequest):
    csv: str = Field(max_length=MAX_BYTES)
    header: StrictBool
    null_value: FiniteFloat | None = Field(None, strict=True)
    sigma1: FiniteFloat | None = Field(None, gt=0, strict=True)
    sigma2: FiniteFloat | None = Field(None, gt=0, strict=True)


def _read_csv(text: str, header: bool, allow_empty_tail: bool) -> tuple[list[str], list[np.ndarray]]:
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError(f"CSV 最多 {MAX_BYTES:,} 字节。")
    reader = csv.reader(StringIO(text.removeprefix("\ufeff"), newline=""), strict=True)
    names = None
    columns: list[list[float]] = []
    ended = set()
    data_rows = 0
    try:
        for row in reader:
            if not row:
                continue
            if names is None:
                if len(row) not in (1, 2):
                    raise ValueError("CSV 必须包含 1 列或 2 列。")
                columns = [[] for _ in row]
                if header:
                    names = [cell.strip() for cell in row]
                    if not all(names) or len(set(names)) != len(names) or any(len(name) > 100 for name in names):
                        raise ValueError("表头列名须非空、互异且最多 100 个字符。")
                    continue
                names = [f"第 {column} 列" for column in range(1, len(row) + 1)]
            if len(row) != len(names):
                raise ValueError(f"CSV 第 {reader.line_num} 行的列数与首行不一致。")
            data_rows += 1
            if data_rows > MAX_ROWS:
                raise ValueError(f"CSV 最多 {MAX_ROWS:,} 行数据。")
            cells = [cell.strip() for cell in row]
            if not any(cells):
                raise ValueError(f"CSV 第 {reader.line_num} 行没有数值。")
            for column, cell in enumerate(cells):
                if allow_empty_tail and not cell:
                    ended.add(column)
                    continue
                if column in ended:
                    raise ValueError(f"CSV 第 {reader.line_num} 行第 {column + 1} 列之前有空值。独立组只允许在列尾留空。")
                try:
                    value = float(cell)
                except ValueError:
                    raise ValueError(f"CSV 第 {reader.line_num} 行第 {column + 1} 列含空值或非数字。") from None
                if not isfinite(value):
                    raise ValueError(f"CSV 第 {reader.line_num} 行第 {column + 1} 列须为有限数值。")
                columns[column].append(value)
    except csv.Error:
        raise ValueError(f"CSV 第 {reader.line_num} 行格式无效，请核对逗号和引号。") from None
    if not columns or not all(columns):
        raise ValueError("CSV 每列至少要有一个数值观测。")
    return names, [np.asarray(column, dtype=float) for column in columns]


def _summary(label: str, sample: np.ndarray) -> dict:
    n = len(sample)
    lo, hi = float(np.min(sample)), float(np.max(sample))
    with np.errstate(over="raise", invalid="raise"):
        if lo == hi:
            mean, median, variance = lo, lo, 0.0 if n > 1 else None
            # Equal bounds are meaningful for a point mass. The UI can still show its count.
            histogram = [{"left": lo, "right": hi, "count": n}]
        else:
            mean = float(np.mean(sample))
            median = float(np.median(sample))
            variance = float(np.var(sample, ddof=1))
            edges = np.unique(np.linspace(lo, hi, min(24, ceil(sqrt(n))) + 1))
            counts, edges = np.histogram(sample, edges)
            histogram = [{"left": float(left), "right": float(right), "count": int(count)}
                         for left, right, count in zip(edges[:-1], edges[1:], counts, strict=True)]
    return {"label": label, "n": n, "mean": mean, "variance": variance, "median": median,
            "minimum": lo, "maximum": hi, "histogram": histogram}


def _diagnostic(name: str, label: str, result, alpha: float, premise: str, unavailable: str) -> dict:
    if result is None or not isfinite(result.statistic) or not isfinite(result.pvalue):
        return {"name": name, "label": label, "statistic": None, "p_value": None, "interpretation": unavailable}
    if result.pvalue <= alpha:
        interpretation = f"p≤α，在此显著性水平下拒绝{premise}假设。"
    else:
        interpretation = f"p>α，未拒绝{premise}假设。未拒绝不能证明前提成立。"
    return {"name": name, "label": label, "statistic": float(result.statistic),
            "p_value": float(result.pvalue), "interpretation": interpretation}


def _diagnostics(spec: CSVRequest, labelled: list[tuple[str, np.ndarray]], samples: list[np.ndarray]) -> list[dict]:
    checks = []
    for label, sample in labelled:
        valid = len(sample) >= 3 and np.any(sample != sample[0])
        checks.append(_diagnostic("shapiro", f"{label} · Shapiro–Wilk", stats.shapiro(sample) if valid else None,
                                  spec.alpha, "正态", "Shapiro–Wilk 至少需要 3 个观测，且样本须有变异。"))
    if spec.design == "independent":
        # The Brown–Forsythe form uses absolute deviations from each group median.
        # Zero residual variance gives a degenerate approximate F statistic.
        deviations = [np.abs(sample - np.median(sample)) for sample in samples]
        valid = all(len(sample) >= 2 for sample in samples) and any(np.any(d != d[0]) for d in deviations)
        check = stats.levene(*samples, center="median") if valid else None
        checks.append(_diagnostic("levene", "Levene 检验（中位数中心）", check, spec.alpha, "方差相等",
                                  "两组至少各需 2 个观测，且组内绝对离差须有变异。"))
    return checks


def _alternative(name: str, result, hypothesis: str, limit: str) -> dict:
    return {"name": name, "statistic": float(result.statistic) if result else None,
            "p_value": float(result.pvalue) if result else None, "hypothesis": hypothesis, "interpretation": limit}


def _alternative_methods(spec: CSVRequest, samples: list[np.ndarray], null: float) -> list[dict]:
    if spec.design == "unknown":
        return []
    if spec.parameter == "variance":
        if spec.design != "independent" or spec.goal != "test" or null != 1 or spec.alternative != "two-sided":
            return [_alternative("MAD / IQR", None, "描述中位绝对离差或四分位距。",
                                 "可说明样本的典型离散程度。它们与总体方差是不同参数，不能直接检验指定总体方差或方差比。")]
        deviations = [np.abs(group - np.median(group)) for group in samples]
        valid = all(len(group) >= 3 for group in samples) and np.any(np.concatenate(deviations) != deviations[0][0])
        result = stats.fligner(*samples, center="median") if valid else None
        return [_alternative("Fligner–Killeen 离散程度检验", result, "双侧比较两独立组的离散程度。",
                             "基于距组中位数的秩，对非正态较稳健。组形状差异也可能影响结论，不能给出指定方差比的精确检验。"
                             if valid else "各组至少需要 3 个观测，且中位绝对离差不能全部相同。")]
    if spec.goal != "test":
        return []
    if spec.design == "independent":
        result = stats.mannwhitneyu(samples[0] - null, samples[1], alternative=spec.alternative, method="auto")
        return [_alternative("Mann–Whitney U", result, "原假设为第一组减去指定差值后，与第二组分布相同。",
                             "单侧针对随机排序方向。两组形状相近且可视为位置平移时，可解释为位置差；不直接检验均值差。")]

    delta = samples[0] - null
    nonzero = delta[delta != 0]
    positives = int(np.count_nonzero(nonzero > 0))
    sign = stats.binomtest(positives, len(nonzero), p=0.5, alternative=spec.alternative) if len(nonzero) else None
    signed_rank = stats.wilcoxon(delta, alternative=spec.alternative, method="auto") if len(nonzero) >= 3 else None
    return [
        _alternative("Wilcoxon 符号秩检验", signed_rank, "观测量相对指定值的差在零附近对称。",
                     "只在各差独立、差值分布近似对称时解释为位置差检验。不直接检验均值。"
                     if signed_rank else "至少需要 3 个非零差。"),
        _alternative("符号检验", sign, "非零差的正负号等概率。",
                     "忽略零差。连续条件下可检验中位数；样本较小时功效有限。"
                     if sign else "全部为零差，无有效符号。"),
    ]


class Pivot(NamedTuple):
    estimate: float
    distribution: object
    df: int | float | list[int] | None
    scale: float
    multiplicative: bool


def _pivot(spec: CSVRequest, method: str, summaries: list[dict]) -> Pivot | str:
    a = summaries[0]
    n, v = a["n"], a["variance"]
    if method in {"one_z", "paired_z", "two_z"}:
        if spec.sigma1 is None:
            return "请填写差值总体标准差 σᴅ。" if method == "paired_z" else "请填写总体标准差 σ₁。"
        se1 = spec.sigma1 / sqrt(n)
        if method != "two_z":
            return Pivot(a["mean"], stats.norm, None, se1, False)
        if spec.sigma2 is None:
            return "请填写第二个总体的标准差 σ₂。"
        b = summaries[1]
        return Pivot(a["mean"] - b["mean"], stats.norm, None, float(np.hypot(se1, spec.sigma2 / sqrt(b["n"]))), False)
    if v is None or (len(summaries) == 2 and summaries[1]["variance"] is None):
        return "每个用于估计方差的样本至少需要 2 个观测。"
    if method in {"one_t", "paired_t"}:
        return Pivot(a["mean"], stats.t(n - 1), n - 1, sqrt(v / n), False)
    if method == "chi_square":
        return Pivot(v, stats.chi2(n - 1), n - 1, (n - 1) * v, True)

    b = summaries[1]
    m, w = b["n"], b["variance"]
    if method == "variance_f":
        if w == 0 or v == 0:
            return "F 法需要两组样本方差均为正。"
        return Pivot(v / w, stats.f(n - 1, m - 1), [n - 1, m - 1], v / w, True)
    if method == "pooled_t":
        df = n + m - 2
        pooled = ((n - 1) / df) * v + ((m - 1) / df) * w
        return Pivot(a["mean"] - b["mean"], stats.t(df), df, sqrt(pooled * (1 / n + 1 / m)), False)
    u1, u2 = v / n, w / m
    total = u1 + u2
    if total == 0:
        return "Welch t 的估计标准误为零，无法建立统计量。"
    df = 1 / ((u1 / total) ** 2 / (n - 1) + (u2 / total) ** 2 / (m - 1))
    return Pivot(a["mean"] - b["mean"], stats.t(df), df, sqrt(total), False)


def _cutoffs(distribution, side: str, alpha: float) -> tuple[float | None, float | None]:
    if side == "less":
        return float(distribution.ppf(alpha)), None
    if side == "greater":
        return None, float(distribution.isf(alpha))
    return float(distribution.ppf(alpha / 2)), float(distribution.isf(alpha / 2))


def _chart(spec: CSVRequest, distribution, label: str, observed: float,
           critical: tuple[float | None, float | None], p_bounds: tuple[float | None, float | None]) -> dict:
    # Start from a central display window instead of stretching for extreme observations.
    # Equal-tail boundaries use the sampling distribution's quantiles, including asymmetry.
    q = np.concatenate((np.geomspace(0.0005, 0.05, 30), np.linspace(0.05, 0.95, 141),
                        1 - np.geomspace(0.05, 0.0005, 30)))
    grid = distribution.ppf(q)
    low, high = float(grid[0]), float(grid[-1])
    markers = [x for x in (*critical, *p_bounds, observed) if x is not None and low <= x <= high]
    grid = np.unique(np.concatenate((grid, markers)))
    density = distribution.pdf(grid)

    def tails(bounds):
        masks = (grid <= bounds[0] if bounds[0] is not None else None,
                 grid >= bounds[1] if bounds[1] is not None else None)
        return [{"x": grid[mask].tolist(), "y": density[mask].tolist()} for mask in masks if mask is not None]

    return {"label": label, "x": grid.tolist(), "y": density.tolist(), "critical": [x for x in critical if x is not None],
            "statistic": observed, "alternative": spec.alternative,
            "critical_tails": tails(critical), "p_value_tails": tails(p_bounds)}


def _float_text(value: float | None, default: str = "") -> str:
    return default if value is None else f"{value:.6g}"


def _inference(spec: CSVRequest, method: dict, summaries: list[dict], null: float) -> tuple[dict | None, dict | None, str | None]:
    pivot = _pivot(spec, method["id"], summaries)
    if isinstance(pivot, str):
        return None, None, pivot
    estimate, distribution, df, scale, multiplicative = pivot
    if scale == 0:
        return None, None, "样本变异或标准误为零，无法建立所选统计量。"
    lower_cut, upper_cut = critical = _cutoffs(distribution, spec.alternative, spec.alpha)
    if multiplicative:
        ci = (0.0 if upper_cut is None else scale / upper_cut, None if lower_cut is None else scale / lower_cut)
    else:
        ci = (None if upper_cut is None else estimate - scale * upper_cut,
              None if lower_cut is None else estimate - scale * lower_cut)
    interval = f"({_float_text(ci[0], '−∞')}, {_float_text(ci[1], '+∞')})"
    df_text = "、".join(map(str, df)) if isinstance(df, list) else _float_text(df)
    law = f"参考分布 {method['distribution']}" + (f"，自由度 {df_text}" if df is not None else "")
    details = f"{parameter_name(spec)}的点估计为 {_float_text(estimate)}"
    level = f"{1 - spec.alpha:.6%}".rstrip("% ").rstrip("0").rstrip(".") + "%"
    if spec.goal == "estimate":
        observed = p_value = rejection = density = None
        conclusion = f"{details}，{level} 置信区间为 {interval}。"
        steps = normalized_steps(f"估计{parameter_name(spec)}，置信水平为 {level}。",
                                 "依题设或研究设计核对前提，结合样本诊断判断是否适用。",
                                 f"{details}，{law}。",
                                 f"{direction_rule(spec)}从分位数反解参数区间。", conclusion)
    else:
        observed = scale / null if multiplicative else (estimate - null) / scale
        if not isfinite(observed):
            raise ArithmeticError("统计量超出浮点计算范围，请调整数据单位或基准值。")
        left, right = float(distribution.cdf(observed)), float(distribution.sf(observed))
        if spec.alternative == "less":
            p_value, p_bounds = left, (observed, None)
        elif spec.alternative == "greater":
            p_value, p_bounds = right, (None, observed)
        else:
            tail = min(left, right)
            p_value = min(1.0, 2 * tail)
            p_bounds = (observed, float(distribution.isf(tail))) if left <= right else (float(distribution.ppf(tail)), observed)
        rejection = bool(p_value <= spec.alpha)
        comparison = "≤" if rejection else ">"
        direction = {"two-sided": "不等于", "less": "小于", "greater": "大于"}[spec.alternative]
        baseline = _float_text(null)
        conclusion = (f"拒绝原假设。数据支持{parameter_name(spec)}{direction} {baseline}。" if rejection else
                      f"未拒绝原假设。证据不足以认为{parameter_name(spec)}{direction} {baseline}。")
        h0, h1 = {"two-sided": ("=", "≠"), "less": ("≥", "<"), "greater": ("≤", ">")}[spec.alternative]
        steps = normalized_steps(f"令 θ 表示{parameter_name(spec)}。H₀: θ{h0}{baseline}，H₁: θ{h1}{baseline}。",
                                 "依题设或研究设计核对前提，结合样本诊断判断是否适用。",
                                 f"观察统计量为 {_float_text(observed)}，{law}。",
                                 f"{direction_rule(spec)}p={_float_text(p_value)} {comparison} α={spec.alpha:g}。", conclusion)
        density = _chart(spec, distribution, method["distribution"], observed, critical, p_bounds)
    return {"estimate": estimate, "statistic": observed, "df": df, "p_value": p_value,
            "confidence_interval": ci, "reject": rejection, "conclusion": conclusion, "steps": steps}, density, None


def analyze(spec: CSVRequest) -> dict:
    labels, samples = _read_csv(spec.csv, spec.header, allow_empty_tail=spec.design == "independent")
    assumed_count = {"one": 1, "independent": 2, "paired": 2}.get(spec.design)
    if assumed_count is not None and len(samples) != assumed_count:
        raise ValueError(f"所选样本设计需要 {assumed_count} 列数据，CSV 有 {len(samples)} 列。")
    null = spec.null_value if spec.null_value is not None else (0.0 if spec.parameter == "mean" else 1.0)
    if spec.goal == "test" and spec.parameter == "variance" and null <= 0:
        raise ValueError("原假设的总体方差或方差比必须为正。")

    labelled = list(zip(labels, samples, strict=True))
    summaries = [_summary(label, sample) for label, sample in labelled]
    if spec.design == "paired":
        with np.errstate(over="raise", invalid="raise"):
            difference = samples[0] - samples[1]
        labelled = [(f"{labels[0]} − {labels[1]}", difference)]
        summaries.append(_summary(*labelled[0]))
    diagnostics = _diagnostics(spec, [] if spec.design == "unknown" else labelled, samples)
    warnings = []
    if spec.design == "unknown":
        warnings.append("两列等长不能判断配对，先按抽样或实验设计确认哪些观测相互独立。")
    if spec.design == "paired":
        warnings.append("配对由研究设计确定。按 CSV 同一行作差，方向为第一列减第二列。")
    shapiro = [check for check in diagnostics if check["name"] == "shapiro"]
    rejected = [label for (label, sample), check in zip(labelled, shapiro)
                if check["p_value"] is not None and check["p_value"] <= spec.alpha]
    small_reject = any(len(sample) < SMALL_SAMPLE for label, sample in labelled if label in rejected)
    blocked = bool(rejected and (small_reject or spec.parameter == "variance"))
    if rejected:
        warnings.append(f"{'、'.join(rejected)}有偏离正态的证据。"
                        + ("小样本的正态近似缺少支持。" if small_reject else "样本量较大也须结合偏态、尾部和异常值判断。"))
    if any(check["p_value"] is None for check in shapiro):
        warnings.append("部分样本无法做正态性检验，请核对样本量和变异，并依据研究背景判断。")
    compass = decide(spec)
    method = compass["method"]
    if method and method["id"] == "pooled_t" and any(check["name"] == "levene" and check["p_value"] is not None
                                                     and check["p_value"] <= spec.alpha for check in diagnostics):
        warnings.append("Levene 检验提供方差不齐的证据。请核对共同方差依据，或重新选择 Welch t。")
        blocked = True
    alternatives = []
    if rejected or spec.normality == "no":
        alternative_samples = [labelled[0][1]] if spec.design == "paired" else samples
        alternatives = _alternative_methods(spec, alternative_samples, null)
    inference = density = None
    if method and not blocked:
        if rejected:
            warnings.append("下列数值基于选定模型。结合研究背景核查均值推断的近似条件，再解释结果。")
        inference, density, unavailable = _inference(spec, method, summaries[-1:] if spec.design == "paired" else summaries, null)
        if unavailable:
            warnings.append(unavailable)
    elif method and rejected:
        warnings.append("所选经典方法的正态前提受到质疑，暂不输出该方法的推断结论。")
    return {"compass": compass, "summaries": summaries, "diagnostics": diagnostics, "inference": inference,
            "density": density, "warnings": warnings, "alternatives": alternatives}
