"""Analytic and independently simulated checks for the teaching chains."""

from math import ceil, comb, exp, expm1, isfinite, log, log1p, sqrt

import numpy as np
from scipy.stats import binomtest, chi2, nct, norm, t
from sympy import Rational

WILSON_CONFIDENCE = 0.95
WILSON_WIDTH_LIMIT = 0.04
WILSON_Z_SQUARED = float(norm.isf((1 - WILSON_CONFIDENCE) / 2)) ** 2
MAX_TRIALS = 5_000_000
MAX_NORMAL_DRAWS = 30_000_000
COMMON_ASSUMPTION_LIMITATION = "若解析端与模拟端对同一题意或假设有相同的误解，两边可能同时出错。"

BAYES_PARAMETERS = {"prior": 0.001, "sensitivity": 0.95, "false_positive_rate": 0.002}
CASE_PARAMETERS = {
    "bayes_2_3_2": BAYES_PARAMETERS,
    "reused_alarm": BAYES_PARAMETERS,
    "sample_variance": {"n": 8, "mean": 0.0, "sigma": 1.0, "threshold": None},
    "ci_7_2_1": {"n": 10, "sample_mean": 1.416, "sigma": 0.048, "confidence": 0.95},
    "ci_7_2_2": {
        "observations": (12.1, 11.9, 12.4, 12.3, 11.9, 12.1, 12.4, 12.1),
        "confidence": 0.99,
        "critical": "t",
    },
    "sampling_distribution": {"N": 10, "K": 4, "n": 3, "k": 2, "replace": False},
    "square_transform": {"threshold": 1.0},
    "exponential_extrema": {"n": 3, "rate": 1.0, "threshold": 1.0, "statistic": "min"},
    "normal_mean_test": {
        "n": 25, "alpha": 0.05, "effect": 0.4, "alternative": "two-sided",
        "sigma_known": True, "critical": "correct",
    },
}


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} 必须是有限数。")
    return float(value)


def _probability(value, name):
    number = _number(value, name)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} 必须在 [0, 1] 内。")
    return number


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} 必须是至少为 {minimum} 的整数。")
    return value


def _normal_batches(rng, n_trials, n):
    # Bound memory while drawing each replicate's full sample.
    if n_trials * n > MAX_NORMAL_DRAWS:
        raise ValueError("正态模拟的总抽样量超过上限，请减少试验次数或样本量。")
    batch_size = max(1, 250_000 // n)
    for start in range(0, n_trials, batch_size):
        yield rng.standard_normal((min(batch_size, n_trials - start), n))


def _bayes(case, parameters, n_trials, rng):
    for name, value in parameters.items():
        parameters[name] = _probability(value, name)
    prior, sensitivity, false_positive = (
        Rational(str(parameters[name])) for name in BAYES_PARAMETERS
    )
    joint = prior * sensitivity
    conditioning = joint + (1 - prior) * false_positive
    condition_rate = float(conditioning)
    if condition_rate == 0:
        raise ValueError("阳性或报警的概率须大于零，并能用浮点数表示。")
    posterior = joint / conditioning
    answer = {"exact_probability": str(posterior), "conditioning_probability": condition_rate}

    has_condition = rng.random(n_trials) < parameters["prior"]
    positive_rate = np.where(
        has_condition, parameters["sensitivity"], parameters["false_positive_rate"],
    )
    first_positive = rng.random(n_trials) < positive_rate
    if case == "reused_alarm":
        second_positive = first_positive
        selected = first_positive & second_positive
        event = "P(有缺陷 | 两次都报警，第二次复用第一次结果)"
    else:
        selected = first_positive
        event = "P(患病 | 阳性)"
    successes = int(np.count_nonzero(has_condition & selected))
    n_eff = int(np.count_nonzero(selected))
    return float(posterior), answer, event, successes, n_eff, condition_rate, {}


def _sample_variance(parameters, n_trials, rng):
    n = _integer(parameters["n"], "n", 2)
    parameters["mean"] = _number(parameters["mean"], "mean")
    sigma = parameters["sigma"] = _number(parameters["sigma"], "sigma")
    population_variance = sigma * sigma
    if sigma <= 0 or not 0 < population_variance < float("inf"):
        raise ValueError("sigma 及其平方必须为正有限数。")
    threshold = parameters["threshold"]
    threshold = population_variance if threshold is None else _number(threshold, "threshold")
    if threshold < 0:
        raise ValueError("threshold 必须大于或等于零。")
    parameters["threshold"] = threshold
    df = n - 1
    scaled_threshold = threshold / population_variance
    probability = float(chi2.cdf(df * scaled_threshold, df))
    expected_ratio = Rational(df, n)
    answer = {
        "n": n,
        "df": df,
        "threshold": threshold,
        "expected_variance_n_minus_1": population_variance,
        "expected_variance_n": float(expected_ratio * population_variance),
        "expected_variance_ratio": str(expected_ratio),
    }

    successes = 0
    sum_variance_n_minus_1 = 0.0
    sum_variance_n = 0.0
    for samples in _normal_batches(rng, n_trials, n):
        # Centering removes μ. Work in units of σ² until presenting the means.
        residual_squares = np.square(samples - samples.mean(axis=1, keepdims=True)).sum(axis=1)
        variances_n_minus_1 = residual_squares / (n - 1)
        variances_n = residual_squares / n
        successes += int(np.count_nonzero(variances_n_minus_1 <= scaled_threshold))
        sum_variance_n_minus_1 += float(variances_n_minus_1.sum())
        sum_variance_n += float(variances_n.sum())
    simulation = {
        "mean_variance_n_minus_1": sum_variance_n_minus_1 / n_trials * population_variance,
        "mean_variance_n": sum_variance_n / n_trials * population_variance,
    }
    event = "P(S² ≤ threshold)，S² 使用 n−1 作分母"
    return probability, answer, event, successes, n_trials, 1.0, simulation


def _mean_interval(case, parameters, n_trials, rng):
    confidence = parameters["confidence"] = _probability(parameters["confidence"], "confidence")
    if not 0 < confidence < 1:
        raise ValueError("confidence 必须在 (0, 1) 内。")
    tail = (1 - confidence) / 2
    sigma_known = case == "ci_7_2_1"
    if sigma_known:
        n = _integer(parameters["n"], "n", 1)
        sample_mean = parameters["sample_mean"] = _number(parameters["sample_mean"], "sample_mean")
        sigma = parameters["sigma"] = _number(parameters["sigma"], "sigma")
        if sigma <= 0:
            raise ValueError("sigma 必须大于零。")
        critical = float(norm.isf(tail))
        standard_error = sigma / sqrt(n)
        coverage = float(1 - 2 * norm.sf(critical))
        answer = {"population_std": sigma}
    else:
        observations = parameters["observations"]
        if not isinstance(observations, (tuple, list)) or len(observations) < 2:
            raise ValueError("observations 至少需要两个观测值。")
        parameters["observations"] = [_number(value, "observations") for value in observations]
        n = len(observations)
        df = n - 1
        exact = [Rational(str(value)) for value in parameters["observations"]]
        mean = sum(exact) / n
        sample_mean = float(mean)
        sample_std = sqrt(float(sum((value - mean) ** 2 for value in exact) / df))
        standard_error = sample_std / sqrt(n)
        critical_rule = parameters["critical"]
        if critical_rule == "t":
            critical = float(t.isf(tail, df))
        elif critical_rule == "z":
            critical = float(norm.isf(tail))
        else:
            critical = parameters["critical"] = _number(critical_rule, "critical")
            if critical <= 0:
                raise ValueError("critical 必须是 t、z 或正数。")
        coverage = float(1 - 2 * t.sf(critical, df))
        answer = {"df": df, "sample_std": sample_std}

    half_width = critical * standard_error
    answer.update({
        "n": n,
        "sample_mean": sample_mean,
        "critical_value": critical,
        "half_width": half_width,
        "interval": [sample_mean - half_width, sample_mean + half_width],
        "nominal_confidence": confidence,
        "actual_coverage": coverage,
    })
    successes = 0
    # Coverage is location and scale invariant, so sample a standard normal.
    for samples in _normal_batches(rng, n_trials, n):
        centers = samples.mean(axis=1)
        scales = 1.0 if sigma_known else samples.std(axis=1, ddof=1)
        radii = critical * scales / sqrt(n)
        successes += int(np.count_nonzero((centers - radii <= 0) & (0 <= centers + radii)))
    event = "P(双侧均值置信区间覆盖总体均值)"
    return coverage, answer, event, successes, n_trials, 1.0, {}


def sampling_probability(N, K, n, k, replace):
    """Exact probability of k marked items in n draws from a finite population."""
    N, K = _integer(N, "N", 1), _integer(K, "K", 0)
    n, k = _integer(n, "n", 0), _integer(k, "k", 0)
    if K > N or k > n or type(replace) is not bool or (not replace and n > N):
        raise ValueError("需满足 K ≤ N、k ≤ n，不放回时还须 n ≤ N，replace 为布尔值。")
    if replace:
        p = Rational(K, N)
        return comb(n, k) * p ** k * (1 - p) ** (n - k)
    if k > K or n - k > N - K:
        return Rational(0)
    return Rational(comb(K, k) * comb(N - K, n - k), comb(N, n))


def _sampling_distribution(parameters, n_trials, rng):
    N, K, n, k, replace = (parameters[name] for name in ("N", "K", "n", "k", "replace"))
    _integer(N, "N", 1)
    _integer(n, "n", 0)
    if N > np.iinfo(np.int64).max or n > min(10_000, MAX_NORMAL_DRAWS // n_trials):
        raise ValueError("抽样模拟的人群规模或总抽样量超过上限。")
    exact = sampling_probability(N, K, n, k, replace)
    successes = 0
    batch_size = max(1, 250_000 // max(1, n))
    for start in range(0, n_trials, batch_size):
        size = min(batch_size, n_trials - start)
        if replace:
            totals = (rng.integers(0, N, size=(size, n)) < K).sum(axis=1)
        else:
            totals = np.zeros(size, dtype=np.int64)
            for draw in range(n):
                totals += rng.integers(0, N - draw, size=size) < K - totals
        successes += int(np.count_nonzero(totals == k))
    distribution = "binomial" if replace else "hypergeometric"
    answer = {"exact_probability": str(exact), "distribution": distribution}
    event = f"{'有' if replace else '无'}放回抽样中，{n} 次抽中 {k} 个标记项。"
    return float(exact), answer, event, successes, n_trials, 1.0, {}


def _square_transform(parameters, n_trials, rng):
    threshold = parameters["threshold"] = _number(parameters["threshold"], "threshold")
    probability = float(chi2.cdf(threshold, 1))
    answer = {"distribution": "chi_square", "df": 1}
    samples = rng.standard_normal(n_trials)
    successes = int(np.count_nonzero(np.square(samples) <= threshold))
    return probability, answer, "Z² ≤ y，其中 Z 服从标准正态分布。", successes, n_trials, 1.0, {}


def _exponential_extrema(parameters, n_trials, rng):
    n = _integer(parameters["n"], "n", 1)
    if n * n_trials > MAX_NORMAL_DRAWS:
        raise ValueError("指数模拟的总抽样量超过上限。")
    rate = parameters["rate"] = _number(parameters["rate"], "rate")
    threshold = parameters["threshold"] = _number(parameters["threshold"], "threshold")
    statistic = parameters["statistic"]
    if rate <= 0 or statistic not in ("min", "max"):
        raise ValueError("rate 必须为正数，statistic 必须是 min 或 max。")
    scaled = rate * threshold
    if scaled <= 0:
        probability = 1.0
    elif statistic == "min":
        probability = exp(-n * scaled)
    else:
        # Use the stable form of log(1 - exp(-x)) on either side of log(2).
        log_cdf = log(-expm1(-scaled)) if scaled < log(2) else log1p(-exp(-scaled))
        probability = -expm1(n * log_cdf)
    reduction = np.min if statistic == "min" else np.max
    successes = 0
    batch_size = max(1, 250_000 // n)
    for start in range(0, n_trials, batch_size):
        samples = rng.standard_exponential((min(batch_size, n_trials - start), n))
        successes += int(np.count_nonzero(reduction(samples, axis=1) > scaled))
    answer = {"statistic": statistic, "tail": "survival"}
    event = f"{statistic}(X₁,…,Xₙ) > x，Xᵢ 独立同分布于 Exp(λ)。"
    return probability, answer, event, successes, n_trials, 1.0, {}


def rejection_probability(distribution, critical):
    """Probability in the union of the lower and upper rejection tails."""
    lower, upper = critical["lower"], critical["upper"]
    if lower is not None and upper is not None and lower >= upper:
        return distribution.cdf(float("inf"))
    return (distribution.cdf(lower) if lower is not None else 0.0) + (
        distribution.sf(upper) if upper is not None else 0.0
    )


def normal_test_metrics(n, alpha, effect, alternative, critical="correct", *, sigma_known=True):
    """Normal-mean test with signed effect in population standard deviations."""
    if type(sigma_known) is not bool:
        raise ValueError("sigma_known 必须为布尔值。")
    n = _integer(n, "n", 1 if sigma_known else 2)
    alpha = _probability(alpha, "alpha")
    effect = _number(effect, "effect")
    if not 0 < alpha < 1 or not alpha / 2:
        raise ValueError("alpha 必须在 (0, 1) 内且可在计算精度下平分。")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative 必须是 two-sided、greater 或 less。")
    if critical not in ("correct", "wrong_tail"):
        raise ValueError("critical 必须是 correct 或 wrong_tail。")
    shift = sqrt(n) * effect
    if not isfinite(shift):
        raise ValueError("标准化后的均值偏移必须是有限数。")
    split = (alternative == "two-sided") == (critical == "correct")
    tail = alpha / 2 if split else alpha
    cutoff = float(norm.isf(tail) if sigma_known else t.isf(tail, n - 1))
    if not isfinite(cutoff):
        raise ValueError("临界值超出可计算范围。")
    lower = -cutoff if alternative != "greater" else None
    upper = cutoff if alternative != "less" else None
    distribution = norm(loc=shift) if sigma_known else nct(n - 1, shift)
    bounds = {"lower": lower, "upper": upper}
    power = rejection_probability(distribution, bounds)
    if lower is None:
        beta = distribution.cdf(upper)
    elif upper is None:
        beta = distribution.sf(lower)
    elif lower >= upper:
        # Using alpha on each tail can create overlapping rejection regions.
        beta = 0.0
    else:
        left = distribution.cdf(lower)
        beta = (distribution.sf(lower) - distribution.sf(upper) if left > 0.5 else distribution.cdf(upper) - left)
    if not isfinite(power) or not isfinite(beta):
        raise ValueError("检验功效超出可计算范围。")
    size = min(1.0, 2 * tail) if alternative == "two-sided" else tail
    return {"alpha": size, "beta": float(np.clip(beta, 0, 1)), "power": float(np.clip(power, 0, 1)), "shift": shift,
            "critical": bounds}


def _normal_mean_test(parameters, n_trials, rng):
    sigma_known = parameters["sigma_known"]
    n, alpha, effect, alternative, rule = (parameters[name] for name in
                                          ("n", "alpha", "effect", "alternative", "critical"))
    metrics = normal_test_metrics(n, alpha, effect, alternative, rule, sigma_known=sigma_known)
    other_rule = "wrong_tail" if rule == "correct" else "correct"
    answer = {**metrics, "nominal_alpha": float(alpha), "distribution": "z" if sigma_known else "t",
              "df": None if sigma_known else n - 1,
              "counterfactual": normal_test_metrics(n, alpha, effect, alternative, other_rule, sigma_known=sigma_known)}
    lower = -float("inf") if metrics["critical"]["lower"] is None else metrics["critical"]["lower"]
    upper = float("inf") if metrics["critical"]["upper"] is None else metrics["critical"]["upper"]
    counts = []
    for effect_shift in (0.0, effect):
        successes = 0
        for samples in _normal_batches(rng, n_trials, n):
            # Generate the original sample and construct the statistic from that sample.
            statistic = (samples.mean(axis=1) + effect_shift) * sqrt(n)
            if not sigma_known:
                statistic /= samples.std(axis=1, ddof=1)
            successes += int(np.count_nonzero((statistic < lower) | (statistic > upper)))
        counts.append(successes)
    alpha_result = (metrics["alpha"], "H₀ 成立时拒绝 H₀。", counts[0])
    event = "均值达到给定备择值时拒绝 H₀。"
    return (metrics["power"], answer, event, counts[1], n_trials, 1.0, {}), alpha_result


def _needed_effective(probability):
    product = probability * (1 - probability)
    # Start with the normal approximation, then account for Wilson width near 0 and 1.
    width = WILSON_WIDTH_LIMIT
    z_squared = WILSON_Z_SQUARED
    needed = max(1, ceil(z_squared * product / (width / 2) ** 2))
    while 2 * sqrt(z_squared * (needed * product + z_squared / 4)) > width * (needed + z_squared):
        needed += 1
    return needed


def _wilson_check(case, inputs, seed, event, probability, claimed_probability, successes, n_trials, n_eff, condition_rate):
    estimate = None
    interval = None
    width = None
    if n_eff:
        estimate = successes / n_eff
        low, high = binomtest(successes, n_eff).proportion_ci(WILSON_CONFIDENCE, method="wilson")
        interval = [float(low), float(high)]
        width = interval[1] - interval[0]
    checked = probability if claimed_probability is None else claimed_probability
    conflict_review = []
    conflict_details = []
    if width is None or width > WILSON_WIDTH_LIMIT:
        badge = "有效样本不足"
    elif interval[0] <= checked <= interval[1]:
        badge = "模拟与理论相容"
    else:
        badge = "差异待核对"
        conflict_review = ["事件定义", "分母", "抽样规则"]
        conflict_details = [
            {"step": conflict_review[0], "event": event, "probability_checked": checked, "theory": probability},
            {"step": conflict_review[1], "successes": successes, "n_eff": n_eff, "N": n_trials},
            {"step": conflict_review[2], "case": case, "parameters": inputs, "seed": seed},
        ]

    # Without any observed qualifying outcomes, use model probabilities for planning only.
    needed_n_eff = _needed_effective(probability if estimate is None else estimate)
    if n_eff:
        needed_N = (needed_n_eff * n_trials + n_eff - 1) // n_eff
    else:
        numerator, denominator = condition_rate.as_integer_ratio()
        needed_N = (needed_n_eff * denominator + numerator - 1) // numerator
    return {
        "badge": badge,
        "event": event,
        "analytic_probability": probability,
        "claimed_probability": claimed_probability,
        "checked_probability": checked,
        "N": n_trials,
        "n_eff": n_eff,
        "successes": successes,
        "estimate": estimate,
        "wilson_95": interval,
        "wilson_width": width,
        "width_limit": WILSON_WIDTH_LIMIT,
        "needed_n_eff": needed_n_eff,
        "needed_N": needed_N,
        "conflict_review": conflict_review,
        "conflict_details": conflict_details,
    }


def verify_case(
    case: str,
    n_trials: int = 50_000,
    seed: int = 20261128,
    claimed_probability: float | None = None,
    parameters: dict | None = None,
) -> dict:
    """Compare the specified event's theoretical and simulated probabilities."""
    if not isinstance(case, str) or case not in CASE_PARAMETERS:
        raise ValueError(f"未知双校验案例：{case}")
    n_trials = _integer(n_trials, "n_trials", 1)
    if n_trials > MAX_TRIALS:
        raise ValueError(f"n_trials 不能超过 {MAX_TRIALS}。")
    seed = _integer(seed, "seed", 0)
    if claimed_probability is not None:
        claimed_probability = _probability(claimed_probability, "claimed_probability")
    defaults = CASE_PARAMETERS[case]
    if parameters is not None and (not isinstance(parameters, dict) or parameters.keys() - defaults.keys()):
        raise ValueError("parameters 含有此案例不支持的字段。")
    inputs = defaults | (parameters or {})
    rng = np.random.default_rng(seed)
    alpha_result = None
    if case in {"bayes_2_3_2", "reused_alarm"}:
        result = _bayes(case, inputs, n_trials, rng)
    elif case == "sample_variance":
        result = _sample_variance(inputs, n_trials, rng)
    elif case == "normal_mean_test":
        result, alpha_result = _normal_mean_test(inputs, n_trials, rng)
    elif case in DISTRIBUTION_CASES:
        result = DISTRIBUTION_CASES[case](inputs, n_trials, rng)
    else:
        result = _mean_interval(case, inputs, n_trials, rng)
    probability, answer, event, successes, n_eff, condition_rate, simulation = result
    check = _wilson_check(case, inputs, seed, event, probability, claimed_probability, successes, n_trials,
                          n_eff, condition_rate)
    verified = {
        "case": case,
        "parameters": inputs,
        "seed": seed,
        "analytic_answer": answer,
        **check,
        "limitation": COMMON_ASSUMPTION_LIMITATION,
        "simulation_details": simulation,
    }
    if alpha_result is not None:
        alpha_probability, alpha_event, alpha_successes = alpha_result
        alpha_check = _wilson_check(case, inputs, seed, alpha_event, alpha_probability, None, alpha_successes,
                                   n_trials, n_trials, 1.0)
        verified["checks"] = {"alpha": alpha_check, "power": check}
        verified["summary_check"] = "power"
        for badge in ("有效样本不足", "差异待核对"):
            problem = next((name for name, row in (("power", check), ("alpha", alpha_check)) if row["badge"] == badge), None)
            if problem:
                verified.update(verified["checks"][problem])
                verified["summary_check"] = problem
                break
    return verified


DISTRIBUTION_CASES = {
    "sampling_distribution": _sampling_distribution,
    "square_transform": _square_transform,
    "exponential_extrema": _exponential_extrema,
}
