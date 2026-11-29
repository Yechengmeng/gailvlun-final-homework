"""Audit supported mathematical steps using exact arithmetic and explicit premises."""

import ast
import operator
import random
import re
from unicodedata import normalize

import sympy as sp


STATISTICS_RULES = {"unknown_variance_z", "sample_variance_n", "wrong_degrees_of_freedom"}
DISTRIBUTION_RULES = {"sampling_binomial", "inverse_jacobian", "transform_branches", "extrema_event"}
TEST_RULES = {"test_critical_tail", "test_error_type", "p_value_definition"}
FUNCTIONS = {"abs": sp.Abs, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
             "exp": sp.exp, "sqrt": sp.sqrt, "log": sp.log, "ln": sp.log}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.Pow: operator.pow}
CONSTANTS = {"pi": sp.pi, "e": sp.E}
SYMBOL_DOMAINS = {
    "positive": {"positive": True}, "nonnegative": {"nonnegative": True}, "negative": {"negative": True},
    "nonzero": {"nonzero": True}, "integer": {"integer": True}, "probability": {"nonnegative": True},
}
NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?\Z")
CONDITIONAL = re.compile(r"P\(([\w+-]+)\|([\w+-]+)\)\Z")
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")


def _math_text(value):
    if type(value) not in (str, int, float) or len(str(value)) > 240:
        raise ValueError("表达式为空或超出支持范围")
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+", lambda match: f"^({match[0].translate(SUPERSCRIPT)})", str(value))
    text = normalize("NFKC", text).strip().strip("$")
    for old, new in ((r"\left", ""), (r"\right", ""), (r"\cdot", "*"), (r"\times", "*"),
                     (r"\div", "/"), (r"\cap", "∩"), (r"\mid", "|"), (r"\vert", "|"),
                     ("−", "-"), ("×", "*"), ("÷", "/"), ("π", "pi"), (r"\pi", "pi")):
        text = text.replace(old, new)
    text = re.sub(r"\\(?:mathrm|operatorname)\{([A-Za-z]+)\}", r"\1", text)
    before = None
    while before != text:
        before = text
        text = re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", text)
        text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", text)
        text = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", text)
    return text


def _parse(value, domains=None):
    text = _math_text(value).replace("^", "**")
    text = re.sub(r"\\(sin|cos|tan|exp|log|ln)\b", r"\1", text)
    text = re.sub(r"(?<=\d)\s*(?=[a-df-zA-DF-Zα-ω(])|(?<=\))\s*(?=\()", "*", text)
    tree = ast.parse(text, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 48:
        raise ValueError("运算过多")
    requirements = set()

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            token = ast.get_source_segment(text, node)
            if not NUMBER.fullmatch(token) or len(token) > 32:
                raise ValueError("数字超出支持范围")
            return sp.Rational(token)
        if isinstance(node, ast.Name) and re.fullmatch(r"[A-Za-zα-ω][\w]{0,23}", node.id):
            domain = domains.get(node.id) if domains else None
            assumptions = SYMBOL_DOMAINS.get(domain, {}) if isinstance(domain, str) else {}
            return CONSTANTS.get(node.id, sp.Symbol(node.id, real=True, **assumptions))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            left, right = convert(node.left), convert(node.right)
            if isinstance(node.op, ast.Pow):
                if not right.is_Rational or abs(right) > 12 or right.q > 8:
                    raise ValueError("指数超出支持范围")
                if any(isinstance(child, ast.Pow) for child in ast.walk(node.left)):
                    raise ValueError("不支持连续乘方")
                if right.q != 1:
                    requirements.add(("positive" if right < 0 else "nonnegative", left))
                elif right < 0:
                    requirements.add(("nonzero", left))
            elif isinstance(node.op, ast.Div):
                requirements.add(("nonzero", right))
            return BINARY[type(node.op)](left, right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
            function = node.func.id
            argument = convert(node.args[0])
            if function == "sqrt":
                requirements.add(("nonnegative", argument))
            elif function in {"ln", "log"}:
                requirements.add(("positive", argument))
            elif function == "tan":
                requirements.add(("nonzero", sp.cos(argument)))
            return FUNCTIONS[function](argument)
        raise ValueError("不支持的表达式")

    return convert(tree.body), requirements


def _requirement(relation, expression):
    if relation == "nonzero":
        return expression.is_nonzero
    return expression.is_positive if relation == "positive" else expression.is_nonnegative


def _valid(expression):
    return expression.is_real is True and expression.is_finite is True


def _exact_number(value, sample_size=None):
    try:
        expression, requirements = _parse(value)
        substitutions = {sp.Symbol("n", real=True): sample_size} if type(sample_size) is int else {}
        if all(_requirement(relation, part.subs(substitutions)) is True for relation, part in requirements):
            expression = expression.subs(substitutions)
            if not expression.free_symbols and _valid(expression):
                return expression
    except (SyntaxError, TypeError, ValueError, ArithmeticError, RecursionError):
        pass
    return None


def _audit_algebra(left, right, context):
    try:
        symbol_domains = context.get("domains", {})
        symbol_domains = symbol_domains if isinstance(symbol_domains, dict) else {}
        lhs, lhs_domain = _parse(left, symbol_domains)
        rhs, rhs_domain = _parse(right, symbol_domains)
        lhs_domain = {rule for rule in lhs_domain if _requirement(*rule) is not True}
        rhs_domain = {rule for rule in rhs_domain if _requirement(*rule) is not True}
        domains = lhs_domain | rhs_domain
        if any(_requirement(*rule) is False for rule in domains):
            return _result("unverified", "出现无定义的表达式。")
        difference = sp.simplify(lhs - rhs)
        if difference.is_zero is True:
            if lhs_domain == rhs_domain:
                return _result("green", "两边在相同定义域内化简为同一表达式。")
            return _result("yellow", "化简后相同，原式与新式的定义域条件需要补充或证明等价。")

        symbols = lhs.free_symbols | rhs.free_symbols
        for _, expression in domains:
            symbols |= expression.free_symbols
        bindings = context.get("bindings", {})
        bindings = bindings if isinstance(bindings, dict) else {}
        fixed = {symbol: _exact_number(bindings[symbol.name]) for symbol in symbols if symbol.name in bindings}
        if None in fixed.values():
            return _result("unverified", "给定代入值无法精确解析。")
        free = sorted(symbols - set(fixed), key=str)
        rng = random.Random(0)
        probes = [0, 1, -1, sp.S.Half] + [rng.randint(-9, 9) for _ in range(7)] if free else [0]
        agreements = 0
        tried = set()
        for probe in probes:
            values = {symbol: sp.Rational(probe if index == 0 else rng.randint(-9, 9))
                      for index, symbol in enumerate(free)} | fixed
            point = tuple(values.items())
            if point in tried or any(not _in_domain(symbol_domains.get(symbol.name), value) for symbol, value in values.items()):
                continue
            if any(_requirement(rel, expr.subs(values)) is not True for rel, expr in domains):
                continue
            tried.add(point)
            lvalue, rvalue = lhs.subs(values), rhs.subs(values)
            if _valid(lvalue) and _valid(rvalue):
                delta = sp.simplify(lvalue - rvalue)
                if delta.is_zero is False:
                    return _result("red", "找到满足当前定义域条件的精确反例。", "algebra_mismatch",
                        counterexample={"values": {str(key): str(value) for key, value in values.items()},
                                        "left": str(lvalue), "right": str(rvalue)})
                agreements += delta.is_zero is True
        return _result("unverified", "符号化简未证明等价，代入检验未找到精确反例。",
            fallback={"legal_points": len(tried), "agreement_points": agreements})
    except (SyntaxError, TypeError, ValueError, ArithmeticError, RecursionError, NotImplementedError):
        return _result("unverified", "表达式超出逐行符号审计的支持范围。")


def _result(status, reason, error_code=None, **evidence):
    return {"status": status, "reason": reason, "error_code": error_code, **evidence}


def _in_domain(domain, value):
    if domain == "probability":
        return 0 <= value <= 1
    assumptions = SYMBOL_DOMAINS.get(domain, {}) if isinstance(domain, str) else {}
    return all(getattr(value, f"is_{key}") is True for key in assumptions)


def _compact(value):
    try:
        return re.sub(r"\s+", "", _math_text(value)).replace("[", "(").replace("]", ")")
    except ValueError:
        return ""


def _call_argument(text, function):
    match = re.fullmatch(rf"(?:{function})\(([^()]*)\)", text)
    return match[1] if match else ""


def _pair_argument(text, separator):
    parts = text.split(separator) if separator in text else []
    if not parts and separator != "+" and re.fullmatch(r"[A-Z]{2}", text):
        parts = list(text)
    return sorted(parts) if len(parts) == 2 and all(re.fullmatch(r"[\w]+", part) for part in parts) else []


def _matches_pair(part, combined, function, operation, separator):
    match = re.fullmatch(rf"(?:{function})\(([\w]+)\){operation}(?:{function})\(([\w]+)\)", part)
    return bool(match and sorted(match.groups()) == _pair_argument(_call_argument(combined, function), separator))


def _detect_rule(left, right):
    lhs, rhs = _compact(left), _compact(right)
    first, second = CONDITIONAL.fullmatch(lhs), CONDITIONAL.fullmatch(rhs)
    if first and second and first.groups() != second.groups() and first.groups() == second.groups()[::-1]:
        return "conditional_direction"
    for combined, parts in ((lhs, rhs), (rhs, lhs)):
        if _matches_pair(parts, combined, "E", r"\*?", "*"):
            return "expectation_factorization"
        if _matches_pair(parts, combined, "D|Var", r"\+", "+"):
            return "variance_additivity"
        if _matches_pair(parts, combined, "P", r"\*?", "∩"):
            return "event_independence"
        conditional = CONDITIONAL.fullmatch(combined)
        if conditional and parts == f"P({conditional[1]})":
            return "event_independence"
    return None


def _detect_statistics(text, left, right):
    compact = _compact(text).lower()
    if ("置信区间" in compact and re.search(r"(?:用|采用|选)z(?:临界值|分位数)", compact)
            and not re.search(r"(?:不|不能|避免|勿)(?:使用|采用|选用|用)z", compact)):
        return "unknown_variance_z", {}
    lhs, rhs = _compact(left), _compact(right)
    if (lhs in {"S^2", "S^(2)"} and re.match(r"(?:1/n|\(\(1\)/\(n\)\))(?:\*|\\sum|Σ)", rhs)
            and re.search(r"(?:\\bar\{?X|Xbar|xbar)", rhs)):
        return "sample_variance_n", {}
    degree = re.search(r"(?:t分布|χ²分布|χ\^\(2\)分布)(?:的)?自由度(?:=|为)(n(?:-1)?|\d+)\Z", compact)
    if degree:
        return "wrong_degrees_of_freedom", {"used_df": degree[1]}
    return None, {}


def _boolean(facts, key):
    return facts.get(key) if type(facts.get(key)) is bool else None


def _premise(code, premise, supported, contradicted, missing):
    if premise is True:
        return _result("green", supported)
    if premise is False:
        return _result("red", contradicted, code)
    return _result("yellow", missing, code)


def _conditioning_probability(facts, event):
    probabilities = facts.get("event_probabilities")
    if isinstance(probabilities, dict):
        value = _exact_number(probabilities.get(event, probabilities.get(f"P({event})")))
        if value is not None and 0 <= value <= 1:
            return bool(value > 0)
    return _boolean(facts, "conditioning_positive")


def _probability_rule(rule, left, right, facts):
    independence = _boolean(facts, "independent")
    conditionals = [match for value in (left, right) if (match := CONDITIONAL.fullmatch(_compact(value)))]
    conditions = [_conditioning_probability(facts, term[2]) for term in conditionals]
    if False in conditions:
        return _result("red", "题设给出的条件事件概率为零，条件概率无定义。", rule)
    if rule == "event_independence":
        if independence is True and None in conditions:
            return _result("yellow", "已知事件独立，还需确认条件事件的概率为正。", rule)
        return _premise(rule, independence, "题设给出的独立性支持这一步。",
            "题设说明这些事件不独立，不能直接相乘或删去条件。", "需要证明相关事件独立，并确认条件事件概率为正。")
    if rule in {"expectation_factorization", "variance_additivity"}:
        uncorrelated = _boolean(facts, "uncorrelated")
        if uncorrelated is None:
            uncorrelated = _boolean(facts, "zero_covariance")
        if independence is True and uncorrelated is False:
            return _result("yellow", "独立与协方差非零两条材料冲突，需要先核对题设。", rule)
        premise = True if independence is True else uncorrelated
        return _premise(rule, premise, "题设给出的独立性或零协方差支持这一步。",
            "题设给出非零协方差，这一步把协方差项省略了。",
            "需要证明有关矩存在，且两个随机变量独立或协方差为零。")
    equal = _boolean(facts, "conditional_equal")
    probabilities = facts.get("conditional_probabilities", {})
    if isinstance(probabilities, dict):
        values = {_compact(key): value for key, value in probabilities.items()}
        a = _exact_number(values.get(_compact(left)))
        b = _exact_number(values.get(_compact(right)))
        if a is not None and b is not None and 0 <= a <= 1 and 0 <= b <= 1:
            return _premise(rule, a == b, "题设中的两个条件概率恰好相等。",
                "题设中的两个条件概率不同。交换条件会改变分母。", "需要用题设分别计算这两个条件概率。") | {
                    "comparison": {"left": str(a), "right": str(b)}}
    return _premise(rule, equal, "题设已给出这两个条件概率相等。",
        "题设中的两个条件概率不同。交换条件会改变分母。", "需要证明换条件后等式仍成立，通常要用贝叶斯公式计算。")


def _statistics_rule(rule, step, facts):
    sample_size = facts.get("sample_size")
    valid_sample = type(sample_size) is int and sample_size >= 2
    if rule == "unknown_variance_z":
        known = _boolean(facts, "variance_known")
        normal = _boolean(facts, "population_normal")
        approximate = _boolean(facts, "allow_normal_approximation")
        if (known is True and normal is True) or approximate is True:
            return _result("green", "题设满足正态区间公式的条件，或明确允许此处用正态近似。")
        if known is False and (normal is True or (valid_sample and sample_size < 30) or approximate is False):
            return _result("red", "总体方差未知，题设条件无法支持使用 z 临界值。正态总体应使用 t 枢轴量。", rule)
        return _result("yellow", "需要确认总体方差是否已知，以及题设能否支持正态近似。", rule)
    if rule == "sample_variance_n":
        unbiased = _boolean(facts, "unbiased")
        target = facts.get("variance_target")
        denominator = _exact_number(step.get("denominator", facts.get("denominator", "n")), sample_size)
        if valid_sample and denominator is not None and denominator != sample_size:
            return _result("unverified", "转写的分母与待检查的使用 n 规则不一致。")
        if unbiased is True or target in ("unbiased", "sample_variance"):
            return _result("red", "用样本均值计算离差时，无偏样本方差的分母为 n−1。", rule)
        if target == "descriptive_variance" or (target == "normal_mle" and _boolean(facts, "population_normal") is True):
            return _result("green", "题目要求的方差采用分母 n。")
        return _result("yellow", "需要确认题目要求的方差定义，以及离差是围绕样本均值还是已知总体均值。", rule)
    used = _exact_number(step.get("used_df", facts.get("used_df")), sample_size)
    df_expected = facts.get("expected_df", "n-1")
    expected = _exact_number(df_expected, sample_size)
    if used is None or expected is None or used.is_Integer is not True or expected.is_Integer is not True or expected < 1:
        return _result("yellow", "需要确认所用的抽样分布、样本量和自由度。", rule)
    result = _premise(rule, used == expected, "所用自由度与题设的抽样分布一致。",
        "所用自由度与题设的抽样分布不一致。", "需要确认所用的抽样分布和自由度。")
    return result | {"comparison": {"used_df": str(used), "expected_df": str(expected)}}


def _detect_phase5(text, left, right, facts):
    compact = _compact(text).rstrip("。.;；")
    lhs, rhs = _compact(left), _compact(right).rstrip("。.;；")
    if not re.search(r"(?:若|如果|假如|误用|误以为|不能|不服从|不应|不要)", compact):
        if re.search(r"(?:服从二项分布\Z|(?:~|∼)\s*(?:B|Bin|Binom)\([^(),]+,[^(),]+\)\Z)", compact):
            return "sampling_binomial", {}

    if lhs == "f_Y(y)" and rhs.startswith("f_X(") and "+" not in rhs:
        derivative = r"(?:dx/dy|\(\(dx\)/\(dy\)\))"
        factor = re.search(rf"(?:\)\*?)(\|{derivative}\||abs\({derivative}\)|{derivative})\Z", rhs)
        if factor:
            return "inverse_jacobian", {"uses_absolute": factor[1].startswith(("|", "abs("))}
    if lhs == "f_Y(y)" and re.fullmatch(r"f_X\((?:[^()]|\([^()]*\))+\)", rhs):
        return "inverse_jacobian", {"jacobian_present": False}

    if facts.get("transform") == "square" and lhs == "F_Y(y)" and re.fullmatch(r"P\(X(?:≤|<=)sqrt\(y\)\)", rhs):
        return "transform_branches", {"used_branches": 1, "branch": "positive"}

    extrema = re.fullmatch(r"P\((min|max)\((\w+),(\w+)\)([<>≤≥]|[<>]=)(\w+)\)", lhs)
    if extrema:
        which, first, second, operator, threshold = extrema.groups()
        inequality = re.escape(operator + threshold)
        for a, b in ((first, second), (second, first)):
            events = re.fullmatch(rf"P\({a}{inequality}(或|∪|且|∩|,){b}{inequality}\)", rhs)
            if a != b and events:
                return "extrema_event", {"statistic": which, "tail": "cdf" if operator[0] in "<≤" else "survival",
                                         "combination": "union" if events[1] in ("或", "∪") else "intersection"}

    quantile = re.search(r"[<>≤≥]=?-?[zZtT]_\{([^{}]+)\}(?:\([^()]+\))?\Z", compact)
    if quantile and ("拒绝" in compact or re.search(r"(?:\|[ZT]\||[ZT])(?:[<>≤≥])", compact)):
        result = {"tail_probability": quantile[1], "tail_notation": True}
        if "拒绝域" in compact:
            region = compact.partition("拒绝域")[2].lstrip(":=")
            if re.match(r"\|[ZT]\|[>≥]", region) or re.search(r"[ZT].*(?:或|∪)[ZT]", region):
                result["rejection_direction"] = "two-sided"
            elif re.match(r"[ZT][>≥]", region):
                result["rejection_direction"] = "greater"
            elif re.match(r"[ZT][<≤]", region):
                result["rejection_direction"] = "less"
        return "test_critical_tail", result

    definition = re.fullmatch(r"第([一二])类错误(?:是|:|=|为)H_?\{?0\}?(?:为)?([真假])(?:时|,)?"
                              r"(未拒绝|不拒绝|拒绝)H_?\{?0\}?", compact, re.I)
    if definition:
        kind, condition, decision = definition.groups()
        return "test_error_type", {"error_type": "type_i" if kind == "一" else "type_ii",
                                  "condition": "null_true" if condition == "真" else "null_false",
                                  "decision": "reject" if decision == "拒绝" else "fail_to_reject"}

    if not lhs and "=" in compact:
        lhs, _, rhs = compact.partition("=")
    return _detect_test_probability(lhs, rhs, facts)


def _detect_test_probability(lhs, rhs, facts):
    error_type = {"α": "type_i", "β": "type_ii"}.get(lhs.lower().replace(r"\alpha", "α").replace(r"\beta", "β"))
    if error_type:
        definition = re.fullmatch(r"P\((未拒绝|不拒绝|拒绝)H_?\{?0\}?\|H_?\{?0\}?(?:为)?([真假])\)", rhs, re.I)
        if definition:
            return "test_error_type", {"error_type": error_type,
                                      "condition": "null_true" if definition[2] == "真" else "null_false",
                                      "decision": "reject" if definition[1] == "拒绝" else "fail_to_reject"}
    if lhs.lower() not in ("p", "p值", "p-value") or not rhs.startswith("P(") or not rhs.endswith(")"):
        return None, {}
    probability = rhs[2:-1]
    event, separator, given = probability.rpartition("|")
    if separator and re.fullmatch(r"H_?\{?0\}?", event, re.I):
        return "p_value_definition", {"condition": "posterior_null"}
    hypothesis = re.fullmatch(r"H_?\{?([01])\}?(?:为真)?", given, re.I)
    if hypothesis:
        condition = "null_true" if hypothesis[1] == "0" else "null_false"
        inequality = re.fullmatch(r"(\|?)([ZT])\1(<=|>=|[≤≥<>=])\1\2_?\{?obs\}?\1", event, re.I)
        event_claim = None
        if inequality:
            absolute, _, relation = inequality.groups()
            if relation == "=":
                event_claim = "observed_only"
            elif facts.get("alternative") in ("two-sided", "greater", "less"):
                direction = "greater" if relation[0] in ">≥" else "less"
                expected = "two-sided" if absolute and direction == "greater" else direction if not absolute else None
                event_claim = "as_extreme" if expected == facts["alternative"] else "wrong_tail"
        return "p_value_definition", {"condition": condition, "event": event_claim}
    return None, {}


def _distribution_rule(rule, step, facts):
    if rule == "sampling_binomial":
        replacement = _boolean(facts, "replace")
        independent = _boolean(facts, "independent")
        if replacement is False:
            n = facts.get("n", facts.get("sample_size"))
            N, K = facts.get("N"), facts.get("K")
            if (type(n) is int and n in (0, 1)) or (type(K) is int and (K == 0 or type(N) is int and N == K)):
                return _result("green", "这组抽样条件使两种计数分布重合。")
            return _result("red", "有限总体不放回抽样会改变后续命中概率，计数应按超几何分布。", rule)
        if independent is False:
            return _result("red", "题设否定各次抽取独立，不能套用独立伯努利试验的二项分布。", rule)
        return _premise(rule, replacement, "按有放回独立随机抽样使用二项分布。", "",
                        "需确认是否有放回，以及各次抽取是否独立且命中率相同。")

    if rule == "inverse_jacobian":
        if _boolean(step, "jacobian_present") is False:
            factor = _exact_number(facts.get("inverse_abs_derivative"))
            unit = bool(factor == 1) if factor is not None else False if facts.get("transform") == "square" else None
            return _premise(rule, unit, "逆导数绝对值为 1，这个因子可省略。",
                            "密度换元漏乘了逆导数绝对值。", "请补出逆导数绝对值，或说明该因子恒等于 1。")
        absolute = _boolean(step, "uses_absolute")
        sign = facts.get("inverse_derivative_sign")
        if absolute is True or absolute is False and sign in ("positive", "nonnegative"):
            return _result("green", "这一支的密度换元已取逆导数的绝对值，或题设允许直接用非负逆导数。")
        if absolute is False and sign in ("negative", "changes_sign"):
            return _result("red", "密度换元需要逆导数的绝对值，这个逆导数可为负。", rule)
        return _result("yellow", "需要确认逆导数的符号；直接用逆导数须证明它非负。", rule)

    if rule == "transform_branches":
        used, required = step.get("used_branches"), facts.get("required_branches")
        support = facts.get("support")
        if facts.get("transform") == "square" and support in ("both", "nonnegative", "nonpositive"):
            required = 2 if support == "both" else 1
            if step.get("branch") == "positive" and support == "nonpositive":
                return _result("red", "原变量只在非正侧，应从负根分支变换。", rule)
        enough = used >= required if type(used) is int and used >= 1 and type(required) is int and required >= 1 else None
        return _premise(rule, enough, "在适用的变换值域内已考虑题设支持上的原像分支。",
                        "遗漏了题设支持上的原像分支。", "需确认原变量的支持范围及要计入的原像分支。")

    which, tail = (step.get(key, facts.get(key)) for key in ("statistic", "tail"))
    combination = step.get("combination")
    correct = None
    if which in ("min", "max") and tail in ("cdf", "survival") and combination in ("intersection", "union"):
        intersection = (which == "max") == (tail == "cdf")
        correct = combination == ("intersection" if intersection else "union")
    return _premise(rule, correct, "极值事件与逐个分量事件的组合一致。",
                    "最大值不超过阈值、最小值超过阈值都要求各分量同时满足；另两种尾事件用并集。",
                    "需要明确所求的是最大值还是最小值、在哪一侧，以及分量事件怎样组合。")


def _test_rule(rule, step, facts):
    if rule == "test_critical_tail":
        alternative = facts.get("alternative")
        region = step.get("rejection_direction")
        if region and alternative in ("two-sided", "less", "greater") and region != alternative:
            return _result("red", "拒绝域的尾部方向或尾数与备择假设不一致。", rule)
        raw_tail = _compact(step.get("tail_probability")).lower().replace(r"\alpha", "α").replace("alpha", "α")
        used = _exact_number(raw_tail)
        if step.get("tail_notation") and used is not None and used > sp.S.Half:
            return _result("yellow", "分位数下标可能采用累计概率约定，需确认它代表哪一侧的面积。", rule)
        alpha = _exact_number(facts.get("alpha"))
        alpha = alpha if alpha is not None and 0 < alpha < 1 else None
        symbolic_tail = raw_tail.replace("(", "").replace(")", "")
        correct = None
        if alternative in ("two-sided", "less", "greater"):
            split = alternative == "two-sided"
            if symbolic_tail in ("α", "α/2"):
                correct = (symbolic_tail == "α/2") == split
            elif used is not None and alpha is not None:
                correct = used == (alpha / 2 if split else alpha)
        return _premise(rule, correct, "临界值使用了该检验方向对应的尾面积。",
                        "等尾双侧检验把 α 平分到两尾，每尾 α/2；单侧检验使用相应一尾的 α。",
                        "需确认备择方向、名义显著性水平与分位数下标对应的尾面积。")

    if rule == "test_error_type":
        kind, condition, decision = (step.get(key) for key in ("error_type", "condition", "decision"))
        correct = None
        if kind in ("type_i", "type_ii") and condition in ("null_true", "null_false") and decision in ("reject", "fail_to_reject"):
            expected = ("null_true", "reject") if kind == "type_i" else ("null_false", "fail_to_reject")
            correct = (condition, decision) == expected
        return _premise(rule, correct, "错误类型、原假设的真假与检验决策一致。",
                        "第一类错误为 H₀ 真时拒绝 H₀；第二类错误为 H₀ 假时未拒绝 H₀。",
                        "需写出原假设的真假与是否拒绝，才能区分两类错误。")

    condition, event = step.get("condition"), step.get("event")
    if condition in ("null_false", "posterior_null") or event in ("observed_only", "wrong_tail"):
        correct = False
    else:
        correct = True if condition == "null_true" and event == "as_extreme" else None
    return _premise(rule, correct, "p 值在 H₀ 下计算，事件包含与观测一样极端或更极端的结果。",
                    "p 值使用 H₀ 下按备择方向定义的尾概率，事件包含与观测一样极端或更极端的结果。",
                    "需说明计算概率所用的原假设，以及按备择方向取的极端尾事件。")


def audit_steps(steps: list[dict | str], context: dict | None = None) -> dict:
    """Return one deterministic verdict per source line and the first confirmed error."""
    context = context or {}
    declared_facts = context.get("facts", {})
    facts = context | (declared_facts if isinstance(declared_facts, dict) else {})
    results = []
    previous = None
    for number, raw_step in enumerate(steps, start=1):
        step = raw_step if isinstance(raw_step, dict) else {"text": raw_step}
        line = step.get("line", number)
        line = line if type(line) is int and line > 0 else number
        text = step.get("text")
        left, right = step.get("left", step.get("lhs")), step.get("right", step.get("rhs"))
        expression = step.get("expr")
        if left is None and right is None and isinstance(text, str) and text.count("=") == 1:
            left, right = text.split("=", 1)
        if left is None and right is None and expression is not None:
            left, right = previous, expression
        detected = _detect_rule(left, right)
        rule = step.get("rule")
        detected_rule, hints = _detect_statistics(text, left, right)
        if not isinstance(rule, str) or rule not in (STATISTICS_RULES | DISTRIBUTION_RULES | TEST_RULES):
            rule = None
        if rule not in STATISTICS_RULES:
            if detected_rule is None:
                detected_rule, hints = _detect_phase5(text, left, right, facts)
            rule = detected_rule or rule
        if detected:
            result = _probability_rule(detected, left, right, facts)
        elif rule in STATISTICS_RULES:
            result = _statistics_rule(rule, hints | step, facts)
        elif rule in DISTRIBUTION_RULES:
            result = _distribution_rule(rule, step | hints, facts)
        elif rule in TEST_RULES:
            result = _test_rule(rule, step | hints, facts)
        elif left is not None and right is not None:
            result = _audit_algebra(left, right, facts)
        else:
            result = _result("unverified", "此行缺少可比较的等式，需结合题意核对。")
        results.append({"line": line, "text": text if isinstance(text, str) else "", **result})
        previous = right if right is not None else expression
    first_error = next((row for row in results if row["status"] == "red"), None)
    return {"steps": results, "first_error_line": first_error["line"] if first_error else None}
