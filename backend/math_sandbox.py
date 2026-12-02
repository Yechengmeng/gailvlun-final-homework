"""Interpret a bounded mathematical expression for open-question verification."""

import ast
import atexit
from decimal import Decimal
import json
import math
import operator
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import RLock, Thread

import sympy as sp


_TIMEOUT_SECONDS = 4.0
_STARTUP_TIMEOUT_SECONDS = 15.0
_MAX_RESPONSE_LENGTH = 64 * 1024
_MAX_NODES = 120
_MAX_LENGTH = 1200
_MAX_TERMS = 1000
_MAX_BITS = 4096
_MAX_POWER = 64
_NAME = re.compile(r"[A-Za-zα-ωΑ-Ω][A-Za-z0-9α-ωΑ-Ω_]{0,23}\Z")
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]{1,3})?\Z")
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_CONSTANTS = {"pi": sp.pi, "e": sp.E, "oo": sp.oo}
_SYMBOLIC = {"simplify", "expand", "factor", "diff", "integrate", "summation"}
_ELEMENTARY = {"Rational", "Abs", "abs", "sqrt", "exp", "log", "ln", "factorial", "binomial"}
_STATISTICS = {
    "Phi": ("norm", "cdf"), "norm_cdf": ("norm", "cdf"), "norm_sf": ("norm", "sf"),
    "norm_isf": ("norm", "isf"), "binom_pmf": ("binom", "pmf"), "binom_cdf": ("binom", "cdf"),
    "poisson_pmf": ("poisson", "pmf"), "poisson_cdf": ("poisson", "cdf"),
    "expon_cdf": ("expon", "cdf"), "t_cdf": ("t", "cdf"), "t_isf": ("t", "isf"),
    "chi2_cdf": ("chi2", "cdf"), "chi2_isf": ("chi2", "isf"), "f_cdf": ("f", "cdf"),
    "f_isf": ("f", "isf"),
}
_FUNCTIONS = _SYMBOLIC | _ELEMENTARY | _STATISTICS.keys()
_TRANSFORMS = {"simplify": sp.simplify, "expand": sp.expand, "factor": sp.factor}
_INVALID = "表达式不在支持的实数定义域内。"
_COMPLEX = "表达式超出数学工具的复杂度限制。"
_SYNTAX = "只支持白名单中的数学表达式和函数。"


def _parse(text):
    if type(text) is not str or not text.strip() or len(text) > _MAX_LENGTH:
        raise ValueError("表达式为空或超过长度限制。")
    text = text.strip().replace("^", "**")
    try:
        body = ast.parse(text, mode="eval").body
    except (SyntaxError, UnicodeError, RecursionError) as error:
        raise ValueError(_SYNTAX) from error
    nodes = list(ast.walk(body))
    if len(nodes) > _MAX_NODES:
        raise ValueError(_COMPLEX)
    for node in nodes:
        if not isinstance(node, (ast.Constant, ast.Name, ast.Load, ast.Tuple, ast.Call, ast.BinOp,
                                 ast.UnaryOp, ast.UAdd, ast.USub, *_BINARY)):
            raise ValueError(_SYNTAX)
        if isinstance(node, ast.Name) and not _NAME.fullmatch(node.id):
            raise ValueError(_SYNTAX)
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name)
                                          or node.func.id not in _FUNCTIONS or node.keywords):
            raise ValueError(_SYNTAX)
        if isinstance(node, ast.Constant) and type(node.value) not in (int, float):
            raise ValueError(_SYNTAX)
    return text, body, nodes


def _binding_texts(bindings):
    if bindings is None:
        return {}
    if type(bindings) is not dict or len(bindings) > 16:
        raise ValueError("代入值必须是至多 16 个变量与实数的对应关系。")
    texts = {}
    for name, value in bindings.items():
        if type(name) is not str or not _NAME.fullmatch(name) or name in _CONSTANTS or name in _FUNCTIONS:
            raise ValueError("代入变量名无效。")
        if type(value) is int and value.bit_length() <= 128:
            value = str(value)
        elif type(value) is float and math.isfinite(value):
            value = str(value)
        if type(value) is not str:
            raise ValueError("代入值必须是有限实数。")
        texts[name] = value
    return texts


def _bounded(value):
    if not isinstance(value, sp.Expr) or value in (sp.nan, sp.zoo):
        raise ValueError(_INVALID)
    if value not in (sp.oo, -sp.oo) and (value.is_real is False or value.is_finite is False):
        raise ValueError(_INVALID)
    if value.is_Rational and max(int(value.p).bit_length(), int(value.q).bit_length()) > _MAX_BITS:
        raise ValueError(_COMPLEX)
    return value


def _expanded_terms(value):
    if value.is_Add:
        return sum(_expanded_terms(term) for term in value.args)
    if value.is_Mul:
        return math.prod(_expanded_terms(factor) for factor in value.args)
    if value.is_Pow:
        base, exponent = value.args
        terms = _expanded_terms(base)
        if exponent.is_Integer and terms > 1:
            if abs(exponent) > _MAX_POWER or terms > _MAX_TERMS:
                return _MAX_TERMS + 1
            power = int(abs(exponent))
            return math.comb(terms + power - 1, power)
    if any(_expanded_terms(arg) > _MAX_TERMS for arg in value.args if isinstance(arg, sp.Expr)):
        return _MAX_TERMS + 1
    return 1


def _check_complexity(value):
    if sp.count_ops(value) > 300 or _expanded_terms(value) > _MAX_TERMS:
        raise ValueError(_COMPLEX)


def _finite_float(value):
    if value.free_symbols or value.is_real is not True or value.is_finite is not True:
        raise ValueError("统计参数和代入值必须是有限实数。")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("数值超出有限浮点数范围。")
    return number


def _require_count(name, args, *counts):
    if len(args) not in counts:
        raise ValueError(f"{name} 的参数数量不符。")


def _statistic(name, args):
    from scipy import stats

    distribution, operation = _STATISTICS[name]
    if name == "Phi":
        _require_count(name, args, 1)
    elif distribution == "norm":
        _require_count(name, args, 1, 3)
    elif distribution == "expon":
        _require_count(name, args, 1, 2)
    elif distribution in {"binom", "f"}:
        _require_count(name, args, 3)
    else:
        _require_count(name, args, 2)

    values = [_finite_float(arg) for arg in args]
    if operation == "isf" and not 0 < values[0] < 1:
        raise ValueError("上尾概率必须在 0 和 1 之间。")
    if distribution in {"binom", "poisson"} and operation == "pmf" and args[0].is_integer is not True:
        raise ValueError("概率质量函数的取值必须是整数。")
    if distribution == "binom":
        if (args[1].is_integer is not True or not 0 <= args[1] <= 10**9
                or not 0 <= args[2] <= 1):
            raise ValueError("二项分布要求试验次数为支持范围内的非负整数，成功概率在 0 到 1 内。")
    elif distribution == "poisson" and args[1].is_nonnegative is not True:
        raise ValueError("泊松分布的均值必须非负。")
    elif distribution in {"t", "chi2", "f"} and any(value <= 0 for value in values[1:]):
        raise ValueError("自由度必须为正数。")
    elif distribution == "norm" and len(values) == 3 and values[2] <= 0:
        raise ValueError("标准差必须为正数。")
    elif distribution == "expon" and len(values) == 2:
        if values[1] <= 0:
            raise ValueError("指数分布的率参数必须为正数。")
        scale = 1 / values[1]
        if not math.isfinite(scale):
            raise ValueError("指数分布的尺度参数超出支持范围。")
        values = [values[0], 0, scale]

    result = float(getattr(getattr(stats, distribution), operation)(*values))
    if not math.isfinite(result):
        raise ValueError("统计函数未返回有限实数。")
    if name == "t_isf" and args[0] == sp.S.Half:
        return sp.Float(0)
    return sp.Float(result)


class _Interpreter:
    def __init__(self, text, bindings):
        self.text = text
        self.bindings = bindings
        self.requirements = set()

    def convert(self, node, local=None, scoped=frozenset()):
        if local is None:
            local = {}
        if isinstance(node, ast.Constant):
            token = ast.get_source_segment(self.text, node)
            if len(token) > 32 or not _NUMBER.fullmatch(token):
                raise ValueError("数字超出支持范围。")
            decimal = Decimal(token)
            if abs(decimal.adjusted()) > 300 or abs(decimal.as_tuple().exponent) > 330:
                raise ValueError("数字超出支持范围。")
            return sp.Rational(*decimal.as_integer_ratio())
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id]
            if node.id in self.bindings:
                return self.bindings[node.id]
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            if node.id in _FUNCTIONS:
                raise ValueError(_SYNTAX)
            return sp.Symbol(node.id, real=True)
        if isinstance(node, ast.UnaryOp):
            value = self.convert(node.operand, local, scoped)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left = self.convert(node.left, local, scoped)
            right = self.convert(node.right, local, scoped)
            if isinstance(node.op, ast.Div):
                self.require(right, "nonzero", scoped)
            elif isinstance(node.op, ast.Pow):
                if right in (sp.oo, -sp.oo) or (right.is_number and abs(right) > _MAX_POWER):
                    raise ValueError(_COMPLEX)
                if right.is_Rational and right.q > _MAX_POWER:
                    raise ValueError(_COMPLEX)
                if right.is_integer is not True:
                    domain = "nonnegative" if right.is_nonnegative is True else "positive"
                    self.require(left, domain, scoped)
                elif right.is_nonnegative is not True:
                    self.require(left, "nonzero", scoped)
            return _bounded(_BINARY[type(node.op)](left, right))
        if isinstance(node, ast.Call):
            return _bounded(self.call(node.func.id, node.args, local, scoped))
        raise ValueError(_SYNTAX)

    def require(self, left, property_name, scoped):
        valid = getattr(left, f"is_{property_name}")
        if valid is False:
            raise ValueError(_INVALID)
        if valid is None and not (left.free_symbols & scoped):
            self.requirements.add((property_name, left))

    def call(self, name, arguments, local, scoped):
        if name in {"integrate", "summation"}:
            return self.range_call(name, arguments, local, scoped)
        if name == "diff":
            return self.derivative(arguments, local, scoped)
        args = [self.convert(arg, local, scoped) for arg in arguments]
        if name in _STATISTICS:
            return _statistic(name, args)
        if name in _TRANSFORMS:
            _require_count(name, args, 1)
            _check_complexity(args[0])
            return _TRANSFORMS[name](args[0])
        if name == "Rational":
            _require_count(name, args, 1, 2)
            if any(not arg.is_Rational for arg in args) or len(args) == 2 and args[1] == 0:
                raise ValueError("Rational 只接受有理数，且分母必须非零。")
            return args[0] / args[1] if len(args) == 2 else args[0]
        if name in {"factorial", "binomial"}:
            _require_count(name, args, 1 if name == "factorial" else 2)
            for arg in args:
                self.require(arg, "integer", scoped)
                self.require(arg, "nonnegative", scoped)
                if arg.is_number and arg > 500:
                    raise ValueError(_COMPLEX)
            return (sp.factorial if name == "factorial" else sp.binomial)(*args)
        if name in {"log", "ln"}:
            _require_count(name, args, *((1, 2) if name == "log" else (1,)))
            for arg in args:
                self.require(arg, "positive", scoped)
            if len(args) == 2:
                self.require(args[1] - 1, "nonzero", scoped)
            return sp.log(*args)
        _require_count(name, args, 1)
        if name == "sqrt":
            self.require(args[0], "nonnegative", scoped)
            return sp.sqrt(args[0])
        if name == "exp":
            return sp.exp(args[0])
        return sp.Abs(args[0])

    def variable(self, node, local):
        if not isinstance(node, ast.Name) or node.id in _CONSTANTS or node.id in _FUNCTIONS:
            raise ValueError("求导、积分或求和变量必须是变量名。")
        if node.id in local:
            return local[node.id]
        return sp.Symbol(node.id, real=True)

    def derivative(self, arguments, local, scoped):
        _require_count("diff", arguments, 2, 3)
        variable = self.variable(arguments[1], local)
        term = self.convert(arguments[0], local | {variable.name: variable}, scoped)
        order = self.convert(arguments[2], local, scoped) if len(arguments) == 3 else sp.S.One
        if not order.is_Integer or not 0 <= order <= 4:
            raise ValueError("求导阶数必须是 0 到 4 的整数。")
        _check_complexity(term)
        result = sp.diff(term, variable, int(order))
        if variable.name in local or variable.name not in self.bindings:
            return result
        binding = {variable: self.bindings[variable.name]}
        for property_name, expression in tuple(self.requirements):
            if variable in expression.free_symbols:
                self.requirements.remove((property_name, expression))
                self.require(expression.subs(binding), property_name, scoped)
        return result.subs(binding)

    def range_call(self, name, arguments, local, scoped):
        summing = name == "summation"
        _require_count(name, arguments, *((2,) if summing else (2, 3)))
        limits = []
        variables = set()
        for limit in reversed(arguments[1:]):
            if not isinstance(limit, ast.Tuple) or len(limit.elts) != 3:
                raise ValueError("积分与求和的区间格式为 (变量, 下界, 上界)。")
            variable_name = self.variable(limit.elts[0], {}).name
            if variable_name in variables:
                raise ValueError("同一函数的积分变量不能重复。")
            variables.add(variable_name)
            lower, upper = (self.convert(node, local, scoped) for node in limit.elts[1:])
            assumptions = {"real": True}
            if summing:
                for bound in (lower, upper):
                    if bound not in (sp.oo, -sp.oo):
                        self.require(bound, "integer", scoped)
                        if bound.is_number and abs(bound) > 10**6:
                            raise ValueError(_COMPLEX)
                if lower.is_Integer and upper.is_Integer and upper - lower > 1000:
                    raise ValueError(_COMPLEX)
                assumptions = {"integer": True}
                if lower.is_nonnegative is True:
                    assumptions["nonnegative"] = True
            elif all(bound.is_extended_nonnegative is True for bound in (lower, upper)):
                assumptions["positive"] = True
            elif all(bound.is_extended_nonpositive is True for bound in (lower, upper)):
                assumptions["negative"] = True
            variable = sp.Dummy(variable_name, **assumptions)
            limits.append((variable, lower, upper))
            local = local | {variable_name: variable}
            if not summing:
                scoped |= {variable}
        term = self.convert(arguments[0], local, scoped)
        if summing:
            variable, lower, upper = limits[0]
            requirements = {(check, expr) for check, expr in self.requirements if variable in expr.free_symbols}
            self.requirements -= requirements
            if lower.is_Integer and upper.is_Integer and lower > upper:
                return sp.S.Zero
            if requirements and (not (lower.is_Integer and upper.is_Integer) or any(
                getattr(expr.subs(variable, value), f"is_{check}") is not True
                for check, expr in requirements for value in range(int(lower), int(upper) + 1)
            )):
                raise ValueError("求和项的实数定义域无法覆盖给定范围。")
        _check_complexity(term)
        function = sp.summation if summing else sp.integrate
        result = function(term, *reversed(limits))
        if result in (sp.oo, -sp.oo) or result.has(sp.Sum, sp.Integral):
            raise ValueError("积分或求和未得到收敛的闭式结果。")
        return result


def _result(value):
    _check_complexity(value)
    approximate = value.has(sp.Float)
    exact = None if approximate else str(value)
    if exact is not None and len(exact) > 3000:
        raise ValueError(_COMPLEX)
    try:
        numeric = _finite_float(value)
    except (ValueError, OverflowError, TypeError):
        numeric = None
    return {"exact": exact, "value": numeric}


def _compare(left, right, left_domain, right_domain):
    _check_complexity(left - right)
    difference = _bounded(sp.simplify(left - right, inverse=False))
    if left.has(sp.Float) or right.has(sp.Float):
        if left.free_symbols or right.free_symbols:
            equal = None
        else:
            equal = math.isclose(_finite_float(left), _finite_float(right), rel_tol=1e-12, abs_tol=0.0)
        return equal, None if difference.has(sp.Float) else _result(difference)["exact"]
    if difference.is_zero is True:
        return True if left_domain == right_domain else None, "0"
    symbols = left.free_symbols | right.free_symbols
    for _, expression in left_domain | right_domain:
        symbols |= expression.free_symbols
    if not symbols:
        return difference.is_zero, _result(difference)["exact"]
    ordered = sorted(symbols, key=str)
    for point in (sp.S.Zero, sp.S.One, sp.S.NegativeOne, sp.S.Half, sp.Integer(2)):
        for offsets in (False, True):
            values = {symbol: point + (index if offsets else 0) for index, symbol in enumerate(ordered)}
            if any(getattr(expr.subs(values), f"is_{check}") is not True
                   for check, expr in left_domain | right_domain):
                continue
            lhs, rhs = left.subs(values), right.subs(values)
            witness = lhs - rhs
            if all(value.is_real is True and value.is_finite is True for value in (lhs, rhs)) and witness.is_zero is False:
                return False, _result(difference)["exact"]
    return None, _result(difference)["exact"]


def _interpret(expressions, binding_expressions):
    bindings = {}
    for name, (text, body, _) in binding_expressions.items():
        interpreter = _Interpreter(text, {})
        value = interpreter.convert(body)
        if interpreter.requirements or value.free_symbols or value.is_real is not True or value.is_finite is not True:
            raise ValueError("代入值必须是有限实数。")
        bindings[name] = value
    values = []
    domains = []
    for text, body, _ in expressions:
        interpreter = _Interpreter(text, bindings)
        values.append(interpreter.convert(body))
        domains.append(interpreter.requirements)
    if len(values) == 1:
        return _result(values[0])
    equal, difference = _compare(*values, *domains)
    return {"difference": difference, "lhs": _result(values[0]), "rhs": _result(values[1]), "equal": equal}


class _MathWorker:
    def __init__(self):
        self.process = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._requests = Queue()
        self._responses = Queue()
        self._thread = Thread(target=self._exchange, daemon=True)
        self._thread.start()

    def _read_response(self):
        line = self.process.stdout.readline(_MAX_RESPONSE_LENGTH + 1)
        if len(line) > _MAX_RESPONSE_LENGTH or not line.endswith("\n"):
            raise OSError("Incomplete math worker response")
        return json.loads(line)

    def _exchange(self):
        # The caller can enforce the deadline even if either pipe blocks.
        try:
            with self.process.stdout, self.process.stdin:
                self._responses.put(self._read_response())
                while (request := self._requests.get()) is not None:
                    self.process.stdin.write(request + "\n")
                    self.process.stdin.flush()
                    self._responses.put(self._read_response())
        except (OSError, ValueError, RecursionError):
            self._responses.put(None)

    def receive(self, timeout):
        try:
            response = self._responses.get(timeout=timeout)
        except Empty as error:
            raise subprocess.TimeoutExpired(self.process.args, timeout) from error
        if response is None:
            raise OSError("Invalid math worker response")
        return response

    def run(self, request):
        self._requests.put(request)
        return self.receive(_TIMEOUT_SECONDS)

    def close(self):
        self._requests.put(None)
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self._thread.join()


_worker = None
_worker_lock = RLock()


def _close_worker():
    global _worker
    with _worker_lock:
        if _worker is not None:
            worker, _worker = _worker, None
            worker.close()


def _run_in_worker(expressions, bindings):
    global _worker
    request = json.dumps({"expressions": expressions, "bindings": bindings}, allow_nan=False)
    compare = len(expressions) == 2
    success_keys = {"difference", "lhs", "rhs", "equal"} if compare else {"exact", "value"}
    error_keys = {"error", "equal"} if compare else {"error"}
    with _worker_lock:
        try:
            if _worker is None or _worker.process.poll() is not None:
                _close_worker()
                _worker = _MathWorker()
                if _worker.receive(_STARTUP_TIMEOUT_SECONDS) != {"ready": True}:
                    raise OSError("Invalid math worker startup response")
            result = _worker.run(request)
            if not isinstance(result, dict) or result.keys() not in (success_keys, error_keys):
                raise OSError("Invalid math worker result")
            return result
        except BaseException:
            _close_worker()
            raise


def _execute(expressions, bindings, *, worker=False):
    compare = len(expressions) == 2
    try:
        bindings = _binding_texts(bindings)
        parsed = [_parse(expression) for expression in expressions]
        fixed = {name: _parse(value) for name, value in bindings.items()}
        nodes = [node for _, _, group in [*parsed, *fixed.values()] for node in group]
        if len(nodes) > 2 * _MAX_NODES:
            raise ValueError(_COMPLEX)
        # Keep literal arithmetic and calls to finite statistical functions local.
        expensive = any(isinstance(node, ast.Pow)
                        or isinstance(node, ast.Call) and node.func.id not in _STATISTICS
                        or compare and isinstance(node, ast.Name) and node.id not in _STATISTICS for node in nodes)
        if worker or not expensive:
            return _interpret(parsed, fixed)
        return _run_in_worker(expressions, bindings)
    except subprocess.TimeoutExpired:
        error = "数学计算超时。"
    except (ValueError, TypeError, ArithmeticError, OSError, RecursionError, NotImplementedError) as exception:
        error = str(exception) if type(exception) is ValueError else "数学计算未能完成。"
    return {"error": error, "equal": None} if compare else {"error": error}


def evaluate_math(expression, bindings=None):
    """Return exact text and a finite numeric value when available, or an error."""
    return _execute((expression,), bindings)


def compare_math(lhs, rhs, bindings=None):
    """Compare on the shared real domain, returning None if equality cannot be proved or disproved."""
    return _execute((lhs, rhs), bindings)


def _serve_worker():
    import scipy.stats  # Finish loading numeric dependencies before accepting work.

    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        result = _execute(request["expressions"], request["bindings"], worker=True)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _serve_worker()
else:
    atexit.register(_close_worker)
