from concurrent.futures import ThreadPoolExecutor
import math
import subprocess
import time
import unittest
from unittest.mock import patch

from backend import math_sandbox


class MathSandboxTests(unittest.TestCase):
    def test_exact_arithmetic_and_bound_symbols(self):
        result = math_sandbox.evaluate_math("(0.1 + 0.2) * Rational(n, 2) + ln(exp(1))", {"n": "2/3"})
        self.assertEqual(result, {"exact": "11/10", "value": 1.1})
        self.assertEqual(math_sandbox.evaluate_math("sqrt(2) + pi")["exact"], "sqrt(2) + pi")
        self.assertEqual(math_sandbox.evaluate_math("Abs(-5)"), {"exact": "5", "value": 5.0})

    def test_symbolic_comparison_and_differentiation(self):
        result = math_sandbox.compare_math("expand((q - 2)^3)", "q^3 - 6*q^2 + 12*q - 8")
        self.assertTrue(result["equal"])
        self.assertEqual(result["difference"], "0")
        self.assertEqual(math_sandbox.evaluate_math("diff(t**3, t)", {"t": 4})["exact"], "48")
        self.assertEqual(math_sandbox.evaluate_math("factor(t**2 - 1)")["exact"], "(t - 1)*(t + 1)")
        self.assertFalse(math_sandbox.compare_math("t**2", "t")["equal"])
        self.assertIsNone(math_sandbox.compare_math("t/t", "1")["equal"])

    def test_definite_integrals_with_lexically_scoped_variables(self):
        result = math_sandbox.evaluate_math("integrate(2*x + y, (x, 0, y), (y, 0, 1))", {"x": 9, "y": 9})
        self.assertEqual(result, {"exact": "2/3", "value": 2 / 3})
        self.assertEqual(math_sandbox.evaluate_math("integrate(exp(-x), (x, 0, oo))")["exact"], "1")
        self.assertEqual(math_sandbox.evaluate_math("integrate(x, (x, 0, x))", {"x": 4})["exact"], "8")

    def test_finite_and_infinite_sums(self):
        self.assertEqual(math_sandbox.evaluate_math("summation(k**2, (k, 1, 4))")["exact"], "30")
        self.assertEqual(math_sandbox.evaluate_math("summation((1/4)**k, (k, 0, oo))")["exact"], "4/3")
        self.assertEqual(math_sandbox.evaluate_math("factorial(5) / binomial(5, 2)")["exact"], "12")

    def test_statistical_functions(self):
        checks = {
            "Phi(0)": 0.5, "norm_cdf(3, 3, 2)": 0.5, "norm_sf(0)": 0.5,
            "norm_isf(0.5)": 0.0, "binom_pmf(1, 2, 0.25)": 0.375,
            "binom_cdf(0, 2, 0.25)": 0.5625, "poisson_pmf(0, 1)": math.exp(-1),
            "poisson_cdf(0, 1)": math.exp(-1), "expon_cdf(1, 2)": 1 - math.exp(-2),
            "t_cdf(0, 9)": 0.5, "t_isf(0.5, 9)": 0.0,
            "chi2_cdf(2, 2)": 1 - math.exp(-1), "chi2_isf(0.5, 2)": 2 * math.log(2),
            "f_cdf(1, 2, 2)": 0.5, "f_isf(0.5, 2, 2)": 1.0,
        }
        for expression, expected in checks.items():
            with self.subTest(expression=expression):
                result = math_sandbox.evaluate_math(expression)
                self.assertIsNone(result["exact"])
                self.assertAlmostEqual(result["value"], expected, places=12)

    def test_rejects_invalid_statistical_and_real_parameters(self):
        expressions = (
            "Phi(oo)", "norm_cdf(0, 0, 0)", "norm_isf(1)", "binom_pmf(1.5, 4, 0.2)",
            "binom_cdf(1, -4, 0.2)", "binom_pmf(1, 4, 1.2)", "poisson_pmf(1, -2)",
            "t_cdf(0, 0)", "chi2_isf(0, 3)", "f_cdf(1, 3, -2)", "expon_cdf(2, 0)",
            "sqrt(-1)", "1/0", "log(0)", "Rational(1, 0)", "summation(k, (k, 0, oo))",
            "binom_pmf(1, 4, 1.000000000000000001)", "summation(k/k, (k, 0, 3))",
            "integrate(sqrt(x)-sqrt(x), (x, -1, -0.5))",
        )
        for expression in expressions:
            with self.subTest(expression=expression):
                self.assertIn("error", math_sandbox.evaluate_math(expression))
        self.assertIn("error", math_sandbox.evaluate_math("x", {"x": float("inf")}))

    def test_statistical_comparison_uses_float_tolerance(self):
        self._reset_worker()
        with patch.object(math_sandbox.subprocess, "Popen", side_effect=AssertionError("no symbolic worker needed")):
            self.assertTrue(math_sandbox.compare_math("t_isf(0.5, 9)", "0")["equal"])
            self.assertTrue(math_sandbox.compare_math("Phi(1)", "0.84134474606854")["equal"])
            self.assertFalse(math_sandbox.compare_math("norm_sf(9)", "0")["equal"])

    def test_rejects_non_math_syntax_and_binding_code(self):
        expressions = (
            "unknown(1)", "(1).real", "sqrt(x=1)", "sqrt(*(4,))", "True", "sqrt('4')",
            "[v for v in (1, 2)]", "(lambda x: x)(1)", "x[0]", "(1, 2)",
        )
        for expression in expressions:
            with self.subTest(expression=expression):
                self.assertIn("error", math_sandbox.evaluate_math(expression))
        self.assertIn("error", math_sandbox.evaluate_math("x", {"x": "'not a number'"}))

    def test_ast_and_symbolic_complexity_limits(self):
        expressions = (
            "+".join(["x"] * 40), "2**(2**64)", "factorial(1000000)",
            "expand((a+b+c+d+e+f+g+h)**64)", "summation(k, (k, 0, 1000000000))",
            "integrate(x*y*z, (x, 0, 1), (y, 0, 1), (z, 0, 1))",
        )
        for expression in expressions:
            with self.subTest(expression=expression):
                self.assertIn("error", math_sandbox.evaluate_math(expression))

    def _reset_worker(self):
        shutdown = getattr(math_sandbox, "_close_worker", None)
        if shutdown is not None:
            shutdown()
            self.addCleanup(shutdown)

    def _record_workers(self, source=None):
        self._reset_worker()
        start = subprocess.Popen
        workers = []

        def launch(args, **kwargs):
            if source is not None and not workers:
                args = [*args[:2], "-c", source, *args[2:]]
            worker = start(args, **kwargs)
            workers.append(worker)
            return worker

        patcher = patch.object(math_sandbox.subprocess, "Popen", side_effect=launch)
        patcher.start()
        self.addCleanup(patcher.stop)
        return workers

    def test_symbolic_calls_reuse_one_live_worker(self):
        workers = self._record_workers()
        self.assertEqual(math_sandbox.evaluate_math("factor(x**2-1)")["exact"], "(x - 1)*(x + 1)")
        start = time.monotonic()
        self.assertTrue(math_sandbox.compare_math("integrate(x, (x, 0, 1))", "1/2")["equal"])
        self.assertLess(time.monotonic() - start, 4.0)
        self.assertEqual(len(workers), 1)
        self.assertIsNone(workers[0].poll())

    def test_concurrent_symbolic_calls_share_one_worker_and_keep_their_results(self):
        workers = self._record_workers()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(math_sandbox.evaluate_math, [f"diff({n}*x, x)" for n in range(1, 9)]))
        self.assertEqual([result["exact"] for result in results], [str(n) for n in range(1, 9)])
        self.assertEqual(len(workers), 1)

    def test_timed_out_computation_kills_worker_and_next_call_starts_cleanly(self):
        workers = self._record_workers("""
import runpy
import sys
import time
import sympy

integrate = sympy.integrate
def delayed_integrate(expression, *args, **kwargs):
    if expression == 7:
        time.sleep(60)
    return integrate(expression, *args, **kwargs)

sympy.integrate = delayed_integrate
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
""")
        self.assertTrue(math_sandbox.compare_math("integrate(x, (x, 0, 1))", "1/2")["equal"])
        start = time.monotonic()
        result = math_sandbox.compare_math("integrate(7, (x, 0, 1))", "7")
        elapsed = time.monotonic() - start
        self.assertIn("超时", result["error"])
        self.assertIsNone(result["equal"])
        self.assertGreaterEqual(elapsed, 3.9)
        self.assertLess(elapsed, 6.0)
        self.assertEqual(len(workers), 1)
        self.assertIsNotNone(workers[0].returncode)
        self.assertTrue(math_sandbox.compare_math("integrate(7, (x, 0, 1))", "7")["equal"])
        self.assertEqual(len(workers), 2)
        self.assertIsNone(workers[1].poll())

    def test_malformed_worker_response_discards_worker(self):
        workers = self._record_workers("""
import runpy
import sys
import sympy

integrate = sympy.integrate
def noisy_integrate(expression, *args, **kwargs):
    print('invalid JSON', flush=True)
    return integrate(expression, *args, **kwargs)

sympy.integrate = noisy_integrate
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
""")
        self.assertEqual(math_sandbox.evaluate_math("integrate(x, (x, 0, 1))"), {"error": "数学计算未能完成。"})
        self.assertIsNotNone(workers[0].returncode)
        self.assertTrue(math_sandbox.compare_math("integrate(x, (x, 0, 1))", "1/2")["equal"])
        self.assertEqual(len(workers), 2)


if __name__ == "__main__":
    unittest.main()
