from math import isfinite, sqrt

import numpy as np
from scipy.stats import beta, chi2, f, nct, norm, t
from sympy import Rational

from backend.tools.dual_verify import normal_test_metrics, rejection_probability, verify_case


CI_GROUPS = 100
NATURAL_FREQUENCY_TOTAL = 10_000


def quantile(distribution, operation, side, value, df=None, df1=None, df2=None):
    family, degrees = {
        "z": (norm, ()), "t": (t, (df,)), "chi2": (chi2, (df,)), "f": (f, (df1, df2)),
    }[distribution]
    if None in degrees:
        raise ValueError("请填写所选分布需要的自由度。")

    result = {
        "distribution": distribution, "operation": operation, "side": side, "value": value,
        "critical_values": None, "probabilities": None, "probability": None,
    }
    if operation == "cdf":
        cdf = float(family.cdf(value, *degrees))
        upper = float(family.sf(value, *degrees))
        two = 2 * min(cdf, upper)
        result["probabilities"] = {"cdf": cdf, "upper": upper, "two": two}
        result["probability"] = {"lower": cdf, "upper": upper, "two": two}[side]
    else:
        if not 0 < value < 1:
            raise ValueError("尾概率 α 必须在 (0, 1) 内。")
        tail = value / 2 if side == "two" else value
        cutoffs = []
        if side in {"lower", "two"}:
            cutoffs.append(float(family.ppf(tail, *degrees)))
        if side in {"upper", "two"}:
            if distribution == "f":
                # Reciprocal F interchanges degrees and avoids subtracting a small tail from 1.
                reciprocal = float(f.ppf(tail, df2, df1))
                cutoffs.append(1 / reciprocal if reciprocal else float("inf"))
            else:
                cutoffs.append(float(family.isf(tail, *degrees)))
        if not all(isfinite(cutoff) for cutoff in cutoffs):
            raise ValueError("该尾概率的临界值超出可表示范围。")
        result["critical_values"] = cutoffs
    return result


def _natural_frequencies(prior, sensitivity, false_positive_rate):
    # Largest remainders keep every cell within one person of its expectation.
    # Equal remainders follow the order below. Use exact decimal input values for ties.
    expected = {
        "true_positive": prior * sensitivity,
        "false_positive": (1 - prior) * false_positive_rate,
        "true_negative": (1 - prior) * (1 - false_positive_rate),
        "false_negative": prior * (1 - sensitivity),
    }
    counts = {key: int(probability * NATURAL_FREQUENCY_TOTAL) for key, probability in expected.items()}
    remainder_order = sorted(
        expected, key=lambda key: expected[key] * NATURAL_FREQUENCY_TOTAL - counts[key], reverse=True,
    )
    for key in remainder_order[:NATURAL_FREQUENCY_TOTAL - sum(counts.values())]:
        counts[key] += 1
    return {"total": NATURAL_FREQUENCY_TOTAL, **counts}


def _posterior(prior, sensitivity, false_positive_rate):
    joint = prior * sensitivity
    positive = joint + (1 - prior) * false_positive_rate
    return float(joint / positive) if positive else None


def bayes_update(prior, sensitivity, false_positive_rate, n_trials, seed, compare):
    verification = verify_case(
        "reused_alarm" if compare else "bayes_2_3_2", n_trials, seed,
        parameters={"prior": prior, "sensitivity": sensitivity, "false_positive_rate": false_positive_rate},
    )
    prior, sensitivity, false_positive_rate = (
        Rational(str(value)) for value in (prior, sensitivity, false_positive_rate)
    )
    grid = {Rational(step, 100) for step in range(101)}
    grid.update(Rational(step, 10 ** power) for power in range(3, 7) for step in range(1, 10))
    grid = sorted(grid | {prior})
    correct = [_posterior(value, sensitivity, false_positive_rate) for value in grid]
    incorrect = None
    counterfactual = None
    if compare:
        squared = (sensitivity ** 2, false_positive_rate ** 2)
        incorrect = [_posterior(value, *squared) for value in grid]
        counterfactual = _posterior(prior, *squared)
    return {
        "natural_frequencies": _natural_frequencies(prior, sensitivity, false_positive_rate),
        "posterior": verification["analytic_probability"],
        "counterfactual_posterior": counterfactual,
        "verification": verification,
        "curve": {"prior": list(map(float, grid)), "correct": correct, "incorrect": incorrect},
    }


def monty_hall(rule, n_trials, seed):
    informed = rule == "informed"
    theory = {"switch": 2 / 3, "stay": 1 / 3} if informed else {"switch": 1 / 2, "stay": 1 / 2}
    rng = np.random.default_rng(seed)
    checkpoints = np.linspace(1, n_trials, min(101, n_trials), dtype=int).tolist()
    curve = []
    start = n_eff = stay_wins = 0
    for stop in checkpoints:
        # By symmetry the first choice is door 0. A winning first choice always stays eligible.
        prizes = rng.integers(0, 3, size=stop - start)
        stay_wins += int(np.count_nonzero(prizes == 0))
        if informed:
            n_eff += stop - start
        else:
            host_choices = rng.integers(1, 3, size=stop - start)
            n_eff += int(np.count_nonzero(prizes != host_choices))
        simulation = {
            "switch": (n_eff - stay_wins) / n_eff if n_eff else None,
            "stay": stay_wins / n_eff if n_eff else None,
        }
        curve.append({"trials": stop, "n_eff": n_eff, **simulation})
        start = stop
    return {"theory": theory, "simulation": simulation, "N": n_trials, "n_eff": n_eff, "curve": curve}


def _interval_summary(label, coverage, centers, radii, mean, sigma):
    intervals = []
    for index, (center, radius) in enumerate(zip(centers, radii), start=1):
        lower = mean + sigma * float(center - radius)
        upper = mean + sigma * float(center + radius)
        if not (isfinite(lower) and isfinite(upper)):
            raise ValueError("总体均值和标准差超出了区间可表示范围。")
        intervals.append({
            "index": index, "lower": lower, "upper": upper, "covers": bool(abs(center) <= radius),
        })
    return {
        "label": label, "theoretical_coverage": coverage,
        "observed_coverage": sum(row["covers"] for row in intervals) / len(intervals),
        "intervals": intervals,
    }


def confidence_interval_coverage(n, confidence, variance_known, counterfactual, seed, mean, sigma):
    variance = sigma * sigma
    if not 0 < variance < float("inf"):
        raise ValueError("总体标准差的平方必须为正有限数。")
    df = n - 1
    tail = (1 - confidence) / 2
    rng = np.random.default_rng(seed)
    centers, variances = np.empty(CI_GROUPS), np.empty(CI_GROUPS)
    for index in range(CI_GROUPS):
        sample = rng.standard_normal(n)
        centers[index], variances[index] = sample.mean(), sample.var(ddof=1)

    z_critical, t_critical = float(norm.isf(tail)), float(t.isf(tail, df))
    sample_errors = np.sqrt(variances / n)
    if variance_known:
        correct = _interval_summary("z 临界值，使用总体标准差 σ", float(1 - 2 * norm.sf(z_critical)),
                                    centers, np.full(CI_GROUPS, z_critical / sqrt(n)), mean, sigma)
    else:
        correct = _interval_summary("t 临界值，自由度 n−1，样本方差分母 n−1",
                                    float(1 - 2 * t.sf(t_critical, df)), centers, t_critical * sample_errors, mean, sigma)

    incorrect = None
    if counterfactual != "none":
        label, cutoff = {
            "z": ("z 临界值，使用样本标准差", z_critical),
            "wrong_df": ("t 临界值，自由度误用 n", float(t.isf(tail, n))),
            "biased_variance": ("t 临界值，样本方差分母误用 n", t_critical * sqrt(df / n)),
        }[counterfactual]
        incorrect = _interval_summary(label, float(1 - 2 * t.sf(cutoff, df)),
                                      centers, cutoff * sample_errors, mean, sigma)

    theoretical_n = (df / n) * variance
    mean_n_minus_1 = float(variances.mean()) * variance
    if not isfinite(mean_n_minus_1):
        raise ValueError("模拟样本方差超出可表示范围。")
    return {
        "groups": CI_GROUPS, "true_mean": mean, "correct": correct, "incorrect": incorrect,
        "sample_variance": {
            "mean_n": mean_n_minus_1 * (df / n), "mean_n_minus_1": mean_n_minus_1,
            "theoretical_n": theoretical_n, "theoretical_n_minus_1": variance,
        },
    }


def mastery_density(alpha, beta_shape):
    x = np.linspace(0, 1, 201)
    return np.column_stack((x, beta.pdf(x, alpha, beta_shape))).tolist()


def power_lab(n, alpha, effect, alternative, compare, sigma_known=True):
    """Densities, rejection areas and power curves for normal-mean tests."""
    if type(compare) is not bool:
        raise ValueError("compare 必须为布尔值。")
    metrics = normal_test_metrics(n, alpha, effect, alternative, sigma_known=sigma_known)
    counterfactual = normal_test_metrics(n, alpha, effect, alternative, "wrong_tail", sigma_known=sigma_known) if compare else None
    lower, upper = metrics["critical"]["lower"], metrics["critical"]["upper"]
    shift = metrics["shift"]
    grid = np.linspace(-5, 5, 161)
    points = [grid, grid + shift]
    points.extend([cutoff - 0.5, cutoff, cutoff + 0.5] for cutoff in (lower, upper) if cutoff is not None)
    z = np.unique(np.concatenate(points))
    if sigma_known:
        h0, h1 = norm.pdf(z), norm.pdf(z - shift)
    else:
        h0, h1 = t.pdf(z, n - 1), nct.pdf(z, n - 1, shift)
        if not np.all(np.isfinite(h1)):
            raise ValueError("当前非中心 t 密度超出数值精度范围，请调小样本量或效应量。")
    density = [{"z": x, "h0": null, "h1": alternative_density}
               for x, null, alternative_density in zip(z.tolist(), h0.tolist(), h1.tolist())]
    left = z <= lower if lower is not None else np.zeros_like(z, dtype=bool)
    right = z >= upper if upper is not None else np.zeros_like(z, dtype=bool)
    middle = ~(left | right)
    if lower is not None:
        middle |= z == lower
    if upper is not None:
        middle |= z == upper

    def segment(side, mask, distribution):
        return {"side": side, "points": [{"z": x, "density": y}
                for x, y in zip(z[mask].tolist(), distribution[mask].tolist())]}

    tails = [(side, mask) for side, mask in (("left", left), ("right", right)) if mask.any()]
    areas = {
        "alpha": [segment(side, mask, h0) for side, mask in tails],
        "beta": [segment("middle", middle, h1)],
        "power": [segment(side, mask, h1) for side, mask in tails],
    }
    effects = np.unique(np.append(np.linspace(-1, 1, 101) * max(1.0, abs(effect)), effect))
    shifts = effects * sqrt(n)
    alternative_distributions = norm(loc=shifts) if sigma_known else nct(n - 1, shifts)
    powers = rejection_probability(alternative_distributions, metrics["critical"]).tolist()
    other_powers = (rejection_probability(alternative_distributions, counterfactual["critical"]).tolist()
                    if counterfactual else [None] * len(effects))
    curve = [{"effect": delta, "power": power, "counterfactual_power": other_power}
             for delta, power, other_power in zip(effects.tolist(), powers, other_powers)]
    return {
        "parameters": {"n": n, "alpha": alpha, "effect": effect, "alternative": alternative, "compare": compare,
                       "sigma_known": sigma_known},
        "metrics": metrics, "counterfactual": counterfactual, "density": density, "areas": areas, "curve": curve,
    }
