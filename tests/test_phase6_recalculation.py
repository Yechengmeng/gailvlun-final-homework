from fractions import Fraction
from itertools import combinations, product
from math import sqrt
from statistics import mean, variance
import unittest

from scipy.stats import norm, t

from backend.exam_questions import generate_exam


class ExamRecalculationTests(unittest.TestCase):
    def test_every_scoring_step_in_seed_6017_against_independent_arithmetic(self):
        pairs = list(combinations(range(8), 2))
        table = {(0, 0): 2, (0, 1): 3, (1, 0): 2, (1, 1): 5}
        alarm_mass = [
            (state, prior * hit ** 2)
            for state, prior, hit in ((True, Fraction(2, 5), Fraction(4, 5)), (False, Fraction(3, 5), Fraction(2, 5)))
        ]
        total_alarms = sum(mass for _, mass in alarm_mass)
        values = {(-1 - 1) ** 2: Fraction(3, 8), (0 - 1) ** 2: Fraction(2, 8), (1 - 1) ** 2: Fraction(3, 8)}
        top = max(values)
        total_mean, total_sd = 100 * 4, sqrt(100 * 16)
        standard = (440 - total_mean) / total_sd
        likelihood_observations = [3, 10, 8, 5]
        cutoff = Fraction(f"{norm.ppf(.975):.3f}")
        obs = [4, 7, 10]
        expected = {
            "event-union": (Fraction(len(set(range(6)) | {5, 6, 7, 8, 9, 10}), 12),),
            "sampling": (Fraction(sum(sum(ball < 2 for ball in pair) == 1 for pair in pairs), len(pairs)),),
            "chi-square-df": (13 - 1,),
            "linear-expectation": (-2 * 2 - 3,),
            "joint-table": (Fraction(sum(mass for (x, _), mass in table.items() if x == 0), sum(table.values())),),
            "alarm-independence": (Fraction(sum(first and first for first in [True] * 4 + [False]), 5),),
            "square-support": (Fraction(sqrt(Fraction(25, 4))) / 3,),
            "sample-extreme": (Fraction(sum(max(pair) == 0 for pair in product((0, 1), repeat=2)), 4),),
            "sampling-pivot": (f"t({15 - 1})",),
            "convolution": (Fraction(min(4, 5) - max(0, 5 - 6), 4 * 6),),
            "screening": (Fraction(4, 5) ** 2, total_alarms, dict(alarm_mass)[True] / total_alarms),
            "discrete-transform": (top, values[top], values[0]),
            "joint-density": (Fraction(1, 2), Fraction(1, 2), 0, Fraction(1**2, 2**2), Fraction(1**2, 2**2)),
            "central-limit": (total_mean, total_sd, standard, Fraction(f"{norm.cdf(standard):.4f}")),
            "point-estimation": (Fraction(sum(likelihood_observations), len(likelihood_observations)), Fraction(1, 2),
                                 Fraction(2 * sum(likelihood_observations), len(likelihood_observations)),
                                 -len(likelihood_observations), max(likelihood_observations)),
            "confidence-interval": ("标准正态分布", 1, cutoff, 12 - cutoff, 12 + cutoff),
            "sample-statistics": (mean(obs), sum((x - mean(obs))**2 for x in obs), variance(obs)),
        }
        paper = generate_exam(6017)
        self.assertEqual({q["template_id"] for q in paper}, set(expected))
        for question in paper:
            with self.subTest(question=question["template_id"]):
                self.assert_steps(question, expected[question["template_id"]])

    def test_unknown_variance_interval_and_reused_alarm_against_alternate_calculations(self):
        paper = {q["template_id"]: q for q in generate_exam(1)}
        cutoff = Fraction(f"{t.ppf(.95, 24):.3f}")
        stderr = 10 // 5
        self.assert_steps(paper["confidence-interval"], ("t 分布", stderr, cutoff * stderr, 19 - cutoff * stderr, 19 + cutoff * stderr))
        self.assert_steps(paper["screening"], (Fraction(4, 5), Fraction(4 + 8, 25), Fraction(4, 4 + 8)))

    def assert_steps(self, question, expected):
        actual = []
        for step in question["steps"]:
            answer = next((item["label"] for item in step.get("choices", []) if item["value"] == step["expected"]), step["expected"])
            try:
                answer = Fraction(answer)
            except ValueError:
                pass
            actual.append(answer)
        self.assertEqual(tuple(actual), expected)
