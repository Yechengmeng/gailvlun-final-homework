"""Run Phase 3 deterministic tests and, optionally, smoke-test a serving app."""

import argparse
import json
import sys
import unittest
from fractions import Fraction
from math import isclose
from pathlib import Path
from urllib.request import Request, urlopen

from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))


def post(base_url, pathname, payload):
    request = Request(
        base_url + pathname, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def smoke(base_url):
    normal = post(base_url, "/api/tools/quantile", {
        "distribution": "z", "operation": "critical", "side": "two", "value": .05,
    })
    lower, upper = normal["critical_values"]
    assert isclose(upper, 1.959963984540054, rel_tol=1e-12)
    assert isclose(lower, -upper, rel_tol=1e-12)

    bayes = post(base_url, "/api/labs/bayes", {
        "prior": .001, "sensitivity": .95, "false_positive_rate": .002,
        "n_trials": 50_000, "seed": 20_261_128, "compare": True,
    })
    counts = bayes["natural_frequencies"]
    assert sum(value for key, value in counts.items() if key != "total") == counts["total"] == 10_000
    assert isclose(bayes["posterior"], float(Fraction(475, 1474)))
    assert bayes["counterfactual_posterior"] > .99
    assert bayes["verification"]["badge"] == "有效样本不足"
    chosen = bayes["curve"]["prior"].index(.001)
    assert isclose(bayes["curve"]["correct"][chosen], bayes["posterior"])
    assert isclose(bayes["curve"]["incorrect"][chosen], bayes["counterfactual_posterior"])

    for rule, theory in (("informed", Fraction(2, 3)), ("random_goat", Fraction(1, 2))):
        monty = post(base_url, "/api/labs/monty-hall", {"rule": rule, "n_trials": 50_000, "seed": 20_261_128})
        assert isclose(monty["theory"]["switch"], float(theory))
        assert abs(monty["simulation"]["switch"] - float(theory)) < .02
        assert monty["curve"][-1]["n_eff"] == monty["n_eff"]
        assert (monty["n_eff"] == monty["N"]) if rule == "informed" else (monty["n_eff"] < monty["N"])

    ci = post(base_url, "/api/labs/ci-coverage", {
        "n": 8, "confidence": .95, "variance_known": False, "counterfactual": "z", "seed": 20_261_128,
    })
    assert ci["groups"] == len(ci["correct"]["intervals"]) == len(ci["incorrect"]["intervals"]) == 100
    assert isclose(ci["correct"]["theoretical_coverage"], .95)
    normal_critical = norm.isf(.025)
    assert isclose(ci["incorrect"]["theoretical_coverage"], 1 - 2 * t.sf(normal_critical, 7), rel_tol=1e-12)
    variance = ci["sample_variance"]
    assert isclose(variance["theoretical_n"], .875)
    assert isclose(variance["theoretical_n_minus_1"], 1)
    assert isclose(variance["mean_n"], variance["mean_n_minus_1"] * .875)
    print("PASS: quantiles, Bayes and paired counterfactual, both Monty Hall rules, CI coverage and variance bias over HTTP.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", help="Also exercise the calculation endpoints through a running app.")
    options = parser.parse_args()
    tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_phase3*.py")
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if not result.wasSuccessful():
        return 1
    if options.base_url:
        smoke(options.base_url.rstrip("/"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
