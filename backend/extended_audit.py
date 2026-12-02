"""Exact extension for steps the sealed audit leaves unverified."""

import re
from unicodedata import normalize

import sympy as sp

from backend.tools.symbolic_audit import (
    SUPERSCRIPT, _audit_algebra, _detect_phase5, _detect_statistics,
    _distribution_rule, _parse, _requirement, _statistics_rule, _test_rule, _valid,
)

IDENTIFIER = r'[A-Z]'
DECIMAL = r'(?:\d+(?:\.\d+)?|\.\d+)'
NUMBER = rf'[+\-]?{DECIMAL}(?:\s*/\s*[+\-]?{DECIMAL})?%?'
OUTER = r'(?<![<>=])(?:<=|>=|[=<>≤≥])(?!=)'
MOMENT = re.compile(r'(Cov|Var|[EDP])\(')
PREFIX = re.compile(r'^(?:(?:\(\d+\)|\d+[、.]|[①-⑳])\s*|(?:解答?|答|由题意|由题可知|由于|因为|所以|可得|故|则)\s*[:：]?\s*(?=[^\u3400-\u9fff]))+')
TEXTBOOK = {
    'probability_bound': '事件概率的性质', 'probability_addition': '事件概率的加法公式 互不相容',
    'event_independence': '事件独立性', 'conditional_direction': '条件概率 贝叶斯公式',
    'conditional_multiplication': '条件概率 乘法定理', 'density_normalization': '连续型随机变量 概率密度',
    'exponential_mean': '指数分布 期望', 'normal_standardization': '正态分布 标准化',
    'transform_branches': '随机变量函数分布 平方变换', 'inverse_jacobian': '函数分布 密度',
    'expectation_linearity': '数学期望的性质', 'variance_additivity': '方差性质 协方差',
    'chebyshev_bound': '切比雪夫不等式', 'clt_standard_error': '中心极限定理',
    'sample_variance_n': '样本方差 无偏估计', 'wrong_degrees_of_freedom': '抽样分布 自由度',
    'unknown_variance_z': '正态总体均值 区间估计', 'test_critical_tail': '单个正态总体均值检验 拒绝域',
    'test_error_type': '假设检验 两类错误', 'p_value_definition': '假设检验 p值',
}


def _plain(text):
    text = re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+', lambda m: '^(' + m[0].translate(SUPERSCRIPT) + ')', text[:24000])
    text = normalize('NFKC', text).replace('$', '')
    for old, new in (
        (r'\varepsilon', 'ε'), (r'\epsilon', 'ε'), (r'\sigma', 'σ'), (r'\mu', 'μ'),
        (r'\rho', 'ρ'), (r'\lambda', 'λ'), (r'\alpha', 'α'), (r'\chi', 'χ'),
        (r'\leq', '≤'), (r'\geq', '≥'), (r'\le', '≤'), (r'\ge', '≥'),
        (r'\cup', '∪'), (r'\cap', '∩'), (r'\mid', '|'), (r'\lvert', '|'), (r'\rvert', '|'), (r'\vert', '|'),
        (r'\left', ''), (r'\right', ''), (r'\cdot', '*'), (r'\times', '*'),
        (r'\bar{X}', 'Xbar'), (r'\bar X', 'Xbar'), (r'\overline{X}', 'Xbar'),
        (r'\,', ''), (r'\!', ''), (r'\(', ''), (r'\)', ''), (r'\[', ''), (r'\]', ''),
        (r'\quad', ' '), (r'\qquad', ' '), ('−', '-'), ('∣', '|'), ('×', '*'), ('÷', '/'),
    ):
        text = text.replace(old, new)
    text = re.sub(r'\\(?:big|Big)(?:g|G)?[lr]?(?![A-Za-z])', '', text)
    text = re.sub(r'\\(?:operatorname|mathrm|text|mathbb)\{([^{}]+)\}', r'\1', text)
    while True:
        replaced = re.sub(r'\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'((\1)/(\2))', text)
        replaced = re.sub(r'\\sqrt\s*\{([^{}]+)\}', r'sqrt(\1)', replaced)
        replaced = re.sub(r'\^\{([^{}]+)\}', r'^(\1)', replaced)
        if replaced == text:
            break
        text = replaced
    text = re.sub(r'(?<![\w])([ED])([A-Z])(?=\s*(?:[=+\-*/、，,。.;；]|$))', r'\1(\2)', text)
    text = re.sub(r'\^\(([12])\)', r'^\1', text)
    return re.sub(r'\b(E|D|P|Var|Cov)\s*\[([^\[\]\n]+)\]', r'\1(\2)', text)


def _line(text):
    text = text.lstrip()
    # Match circled numbering before NFKC changes it into an ordinary digit.
    text = re.sub(r'^[①-⑳]\s*', '', text)
    return PREFIX.sub('', _plain(text).strip()).rstrip('.,;。；，').strip()


def _key(text):
    text = re.sub(r'\s+', '', text)
    text = re.sub(r'^Var\(', 'D(', text)
    text = re.sub(r'^(E\([A-Z])\*([A-Z]\))$', r'\1\2', text)
    text = re.sub(r'(?<=\^)[(]([12])[)]', r'\1', text)
    match = re.fullmatch(r'(Cov|P)\(([A-Z])(?:,|∩)?([A-Z])\)', text)
    if match:
        first, second = sorted(match.groups()[1:])
        return f'Cov({first},{second})' if match[1] == 'Cov' else f'P({first}∩{second})'
    return re.sub(r'^E\(([A-Z])([A-Z])\)$', lambda m: 'E(' + ''.join(sorted(m.groups())) + ')', text)


def _compute(text, bindings=None):
    try:
        clean = text.strip()
        if re.fullmatch(NUMBER, clean) and clean.endswith('%'):
            clean = f'({clean[:-1]})/100'
        expr, domains = _parse(clean)
        bindings = bindings or {}
        symbols = expr.free_symbols.union(*(part.free_symbols for _, part in domains))
        assign = {symbol: bindings[symbol.name] for symbol in symbols if symbol.name in bindings}
        domains = {(check, part.subs(assign)) for check, part in domains}
        if not all(_requirement(check, part) is True for check, part in domains):
            return None
        result = expr.subs(assign)
        if not _valid(result) or any(max(term.p.bit_length(), term.q.bit_length()) > 4096 for term in result.atoms(sp.Rational)):
            return None
        return result
    except (ValueError, SyntaxError, TypeError, ArithmeticError, NotImplementedError, RecursionError):
        return None


def _exact(text, bindings=None):
    value = _compute(text, bindings)
    return value if value is not None and not value.free_symbols else None


def _compare(a, b):
    result = sp.simplify(a - b)
    return result.is_zero


def extract_facts(problem):
    plain = _plain(problem)
    # Terms following the question marker can be goals, not given facts.
    given = re.split(r'求(?:证|解)?|试证|证明|判断|说明', plain, maxsplit=1)[0]
    values = {}
    conflicts = set()

    def put(name, value):
        if value is None or name in conflicts:
            return
        if name in values and _compare(values[name], value) is not True:
            values.pop(name)
            conflicts.add(name)
        else:
            values[name] = value

    fact_name = r'(?:(?:Cov|Var|[EDP])\s*\([^()\n]{1,36}\)|[ED][A-Z]|rho|n_?[12]|[nαρλμεσ]|[xyzt])'
    number_or_fraction = rf'(?:\(\([^()]+\)/\([^()]+\)\)|{NUMBER})'
    for match in re.finditer(rf'(?<![\w])({fact_name})\s*(?:=|为)\s*({number_or_fraction})(?![\d/])', given):
        key = _key(_plain(match[1]))
        value = _exact(match[2])
        # An equality with a further operator is not the stated literal value.
        if re.match(r'\s*[*\/^+\-]\s*[\w(]', given[match.end():]):
            continue
        if value is not None and (key.startswith('D(') and value < 0 or key.startswith('P(') and not 0 <= value <= 1):
            continue
        put('ρ' if key == 'rho' else key, value)
    if sample := re.search(r'样本量(?:为|是|=)\s*(\d{1,12})(?!\d)', given):
        put('n', sp.Integer(sample[1]))

    compact = re.sub(r'\s+', '', given)
    distributions = {}
    for match in re.finditer(r'([A-Z])(?:[~∼]|服从)(N|B|Bin|P|Pois|E|Exp|U)\(([^()]+)\)', compact):
        name, family, parameters = match.groups()
        parameters = tuple(param for param in parameters.split(','))
        distributions[name] = (family, parameters)
        numeric = tuple(_exact(parameter, values) for parameter in parameters)
        if any(value is None for value in numeric):
            continue
        if family == 'N' and len(numeric) == 2 and numeric[1] > 0:
            mean, variance = numeric
        elif family in ('E', 'Exp') and len(numeric) == 1 and numeric[0] > 0:
            rate = numeric[0]
            mean, variance = 1 / rate, 1 / rate ** 2
        elif family in ('P', 'Pois') and len(numeric) == 1 and numeric[0] > 0:
            mean = variance = numeric[0]
        elif family in ('B', 'Bin') and len(numeric) == 2 and numeric[0].is_Integer and numeric[0] >= 0 and 0 <= numeric[1] <= 1:
            count, probability = numeric
            mean, variance = count * probability, count * probability * (1 - probability)
        elif family == 'U' and len(numeric) == 2 and numeric[0] < numeric[1]:
            a, b = numeric
            mean, variance = (a + b) / 2, (b - a) ** 2 / 12
        else:
            continue
        put(f'E({name})', mean)
        put(f'D({name})', variance)

    independent, dependent, uncorrelated, disjoint = set(), set(), set(), set()
    for match in re.finditer(r'([A-Z])(?:和|与|、|,)([A-Z])(?:是)?(?:两个)?(?:事件|随机变量)?(?:彼此|相互|两两)?(不独立|不相关|独立|互斥|互不相容)', compact):
        a, b, kind = match.groups()
        pair = tuple(sorted((a, b)))
        if kind == '独立':
            independent.add(pair)
        elif kind == '不独立':
            dependent.add(pair)
        elif kind == '不相关':
            uncorrelated.add(pair)
        elif kind in ('互斥', '互不相容'):
            disjoint.add(pair)

    variables = sorted(set(re.findall(r'(?:E|D)\(([A-Z])\)', compact)) | set(distributions))
    for index, a in enumerate(variables):
        if f'E({a})' in values and f'D({a})' in values:
            put(f'E({a}^2)', values[f'D({a})'] + values[f'E({a})'] ** 2)
        for b in variables[index + 1:]:
            cross = f'E({a}{b})'
            if all(key in values for key in (cross, f'E({a})', f'E({b})')):
                put(f'Cov({a},{b})', values[cross] - values[f'E({a})'] * values[f'E({b})'])
    if all(key in values for key in ('ρ', 'D(X)', 'D(Y)')) and -1 <= values['ρ'] <= 1:
        put('Cov(X,Y)', values['ρ'] * sp.sqrt(values['D(X)'] * values['D(Y)']))
    for a, b in independent | uncorrelated:
        put(f'Cov({a},{b})', sp.S.Zero)
    for a, b in independent | disjoint:
        if (a, b) in disjoint:
            put(f'P({a}∩{b})', sp.S.Zero)
        if (a, b) in independent and f'P({a})' in values and f'P({b})' in values:
            put(f'P({a}∩{b})', values[f'P({a})'] * values[f'P({b})'])

    covariance = values.get('Cov(X,Y)')
    zero_covariance = covariance == 0 if covariance is not None else None
    return {'values': values, 'conflicts': conflicts, 'independent': independent, 'dependent': dependent,
            'uncorrelated_pairs': uncorrelated, 'uncorrelated': zero_covariance, 'zero_covariance': zero_covariance,
            'disjoint': disjoint, 'distributions': distributions, 'problem': problem,
            'sample_size': int(values['n']) if 'n' in values and values['n'].is_Integer else None}


def public_facts(facts):
    data = {name: str(value) for name, value in facts['values'].items()}
    for field, label in (('independent', '独立'), ('dependent', '不独立'), ('disjoint', '互斥'), ('uncorrelated_pairs', '不相关')):
        for a, b in sorted(facts[field]):
            data[f'{a} 与 {b}'] = label
    return data


def _inside(text, start):
    depth = 1
    for index in range(start, len(text)):
        depth += (text[index] == '(') - (text[index] == ')')
        if not depth:
            return text[start:index], index + 1
    return None, len(text)


def relation_pairs(text):
    text = _line(text)
    depth = 0
    parts = []
    at = 0
    for char in re.finditer(r'[()\[\]{}]|' + OUTER, text):
        if char[0] in '([{':
            depth += 1
        elif char[0] in ')]}':
            depth -= 1
        elif not depth:
            parts.extend((text[at:char.start()].strip(), char[0]))
            at = char.end()
    parts.append(text[at:].strip())
    return [(parts[pos], parts[pos + 1], parts[pos + 2]) for pos in range(0, len(parts) - 2, 2)
            if parts[pos] and parts[pos + 2]]


def _linear(text):
    expr = _compute(text)
    if expr is None or any(not re.fullmatch(IDENTIFIER, str(symbol)) for symbol in expr.free_symbols):
        return None
    terms = {str(symbol): expr.diff(symbol) for symbol in expr.free_symbols}
    if any(coefficient.free_symbols or not _valid(coefficient) for coefficient in terms.values()):
        return None
    constant = expr.subs({symbol: 0 for symbol in expr.free_symbols})
    return terms, constant


def _moment_value(kind, argument, facts, formal=False):
    values = facts['values']
    key = _key(f'{kind}({argument})')
    if not formal and key in values:
        return values[key]
    if key in facts['conflicts']:
        return None
    if kind == 'P':
        union = re.fullmatch(r'P\(([A-Z])∪([A-Z])\)', key)
        if union:
            a, b = union.groups()
            p, q = values.get(f'P({a})'), values.get(f'P({b})')
            joint = values.get(_key(f'P({a}∩{b})'))
            return p + q - joint if all(value is not None for value in (p, q, joint)) else None
        match = re.fullmatch(r'P\(([A-Z])\|([A-Z])\)', key)
        if not match:
            return None
        a, b = match.groups()
        joint = values.get(_key(f'P({a}∩{b})'))
        given = values.get(f'P({b})')
        return joint / given if joint is not None and given is not None and given > 0 else None
    if kind == 'Cov':
        return sp.Symbol('moment_' + re.sub(r'\W', '', key), real=True) if formal and re.fullmatch(r'Cov\([A-Z],[A-Z]\)', key) else None
    linear = _linear(argument)
    if linear is None:
        return None
    terms, constant = linear

    def get(name):
        if name in facts['conflicts']:
            return None
        if formal:
            return sp.Symbol('moment_' + re.sub(r'\W', '', name), real=True)
        return values.get(name)

    result = constant if kind == 'E' else sp.S.Zero
    for variable, coefficient in terms.items():
        value = get(f'{kind}({variable})')
        if value is None:
            return None
        result += (coefficient if kind == 'E' else coefficient ** 2) * value
    if kind == 'D':
        names = sorted(terms)
        for index, a in enumerate(names):
            for b in names[index + 1:]:
                covariance = get(f'Cov({a},{b})')
                if covariance is None:
                    return None
                result += 2 * terms[a] * terms[b] * covariance
    return result


def _expression(text, facts, formal=False):
    text = _plain(text).strip()
    assign = dict(facts['values'])
    parts = []
    start = 0
    while match := MOMENT.search(text, start):
        if match.start() > 0 and text[match.start() - 1].isalpha():
            return None
        parts.append(text[start:match.start()])
        inner, end = _inside(text, match.end())
        if inner is None:
            return None
        kind = 'D' if match[1] == 'Var' else match[1]
        value = _moment_value(kind, inner, facts, formal)
        if value is None:
            return None
        placeholder = f'moment{len(parts)}'
        while placeholder in text:
            placeholder += 'v'
        assign[placeholder] = value
        before, after = text[match.start() - 1:match.start()], text[end:end + 1]
        parts.append(('*' if before == ')' else '') + placeholder + ('*' if after == '(' or (after.isupper() and not MOMENT.match(text, end)) else ''))
        start = end
    parts.append(text[start:])
    return _compute(''.join(parts), assign)


def _verdict(status, reason, code=None, *, checked_value=None, code_conclusion=None):
    result = {'status': status, 'reason': reason, 'error_code': code, 'audit_source': 'extended_symbolic'}
    if code:
        result['textbook_query'] = TEXTBOOK.get(code)
    if checked_value is not None:
        result['checked_value'] = str(checked_value)
    if code_conclusion:
        result['code_conclusion'] = code_conclusion
    return result


def verify_expression(lhs, rhs, facts):
    """Verify an equality independently of explanations proposed by a model."""
    left, right = _expression(lhs, facts), _expression(rhs, facts)
    if left is not None and right is not None:
        equal = _compare(left, right)
        if equal is True:
            return _verdict('green', 'SymPy 核对：等式两边相等。', checked_value=left if not left.free_symbols else None)
        if not (left.free_symbols or right.free_symbols) and equal is False:
            return _verdict('red', f'SymPy 核对：左侧为 {left}，右侧为 {right}。', 'algebra_mismatch', checked_value=left)
    if not (MOMENT.search(lhs) or MOMENT.search(rhs)):
        # Use only safe exact counterexamples for identities with variables on both sides.
        if left is not None and right is not None and left.free_symbols & right.free_symbols:
            audit = _audit_algebra(_plain(lhs), _plain(rhs), {'bindings': public_facts(facts)})
            if audit['status'] == 'red' and 'counterexample' in audit:
                witness = audit['counterexample']
                setting = '、'.join(f'{name}={value}' for name, value in witness['values'].items())
                return _verdict('red', f'SymPy 精确反例：{setting} 时，左侧为 {witness["left"]}，右侧为 {witness["right"]}。', 'algebra_mismatch')
    return None


def _moment_pair(lhs, rhs, facts):
    key = _key(lhs)
    match = re.fullmatch(r'(D|E)\((.+)\)', key)
    if not match:
        return None
    kind, argument = match.groups()
    linear = _linear(argument)
    if linear is None:
        return None
    expected = _moment_value(kind, argument, facts)
    claimed = _expression(rhs, facts)
    code = 'variance_additivity' if kind == 'D' else 'expectation_linearity'
    distribution = facts['distributions'].get(argument)
    if distribution and distribution[0] in ('E', 'Exp'):
        code = 'exponential_mean'
        rate = next(iter(distribution[1]), '')
        if expected is None and _key(rhs) in {rate, rate + '^2'} and re.fullmatch(r'[a-zα-ω]', rate):
            hypothetical = sp.Integer(2)
            checked = 1 / hypothetical if kind == 'E' else 1 / hypothetical ** 2
            exponent = f'{rate}' if kind == 'E' else f'{rate}^2'
            return _verdict('red', f'指数分布的率参数为 {rate}，{key} 应为 1/({exponent})。SymPy 反例：令 {rate}=2，得到 {checked}。', code)
    if expected is not None and claimed is not None and not claimed.free_symbols:
        if _compare(expected, claimed) is True:
            return _verdict('green', f'SymPy 核对：{key} = {expected}。', checked_value=expected)
        names = sorted(linear[0])
        covariance = [f'{cov}={facts["values"][cov]}' for index, a in enumerate(names) for b in names[index + 1:]
                      if (cov := f'Cov({a},{b})') in facts['values']] if kind == 'D' else []
        setup = '、'.join(covariance)
        if setup:
            setup += '，'
        return _verdict('red', f'SymPy 核对：{setup}{key} = {expected}，这一段右侧为 {claimed}。', code,
                        checked_value=expected, code_conclusion=f'{setup}{key} = {expected}')
    formal_left = _moment_value(kind, argument, facts, True)
    formal_right = _expression(rhs, facts, True)
    if formal_left is None or formal_right is None or not MOMENT.search(rhs):
        return None
    diff = sp.simplify(formal_left - formal_right)
    if diff.is_zero:
        return _verdict('green', 'SymPy 核对：系数与线性公式一致。')
    if kind == 'D' and 'Cov(' not in rhs and diff.free_symbols and all(str(symbol).startswith('moment_Cov') for symbol in diff.free_symbols):
        return _verdict('yellow', '这里省略了协方差项。请先由题设证明相关项为零。', code)
    if diff.free_symbols <= (formal_left.free_symbols | formal_right.free_symbols):
        rule = '方差需要平方系数，去掉常数，并保留相应的协方差项。' if kind == 'D' else '期望按原系数逐项相加，常数原样保留。'
        return _verdict('red', f'SymPy 核对：两边的系数或常数项不一致。{rule}', code)
    return None


def _probability_pair(lhs, rhs, facts):
    a, b = _key(lhs), _key(rhs)
    if not re.fullmatch(r'P\(.+\)', a):
        return None
    numeric = _expression(rhs, facts)
    if numeric is not None and not numeric.free_symbols and not 0 <= numeric <= 1:
        return _verdict('red', f'SymPy 核对：右侧为 {numeric}，概率须在 [0,1]。', 'probability_bound')

    values = facts['values']
    addition = re.fullmatch(r'P\(([A-Z])∪([A-Z])\)', a)
    summands = re.fullmatch(r'P\(([A-Z])\)\+P\(([A-Z])\)', b)
    if addition and summands and sorted(addition.groups()) == sorted(summands.groups()) and addition[1] != addition[2]:
        pair = tuple(sorted(addition.groups()))
        joint = values.get(f'P({pair[0]}∩{pair[1]})')
        if joint == 0:
            return _verdict('green', '题给交集概率为零，概率可直接相加。')
        if joint is not None and joint > 0:
            first, second = values.get(f'P({pair[0]})'), values.get(f'P({pair[1]})')
            expected = first + second - joint if first is not None and second is not None else None
            return _verdict('red', f'加法公式漏减交集，题给交集概率为 {joint}。', 'probability_addition', checked_value=expected,
                            code_conclusion=f'P({pair[0]}∪{pair[1]})={expected}' if expected is not None else None)
        return _verdict('yellow', '加法公式一般要减去交集概率。请先确认交集概率为零。', 'probability_addition')

    conditional_a = re.fullmatch(r'P\(([A-Z])\|([A-Z])\)', a)
    conditional_b = re.fullmatch(r'P\(([A-Z])\|([A-Z])\)', b)
    if any(values.get(f'P({conditional[2]})') == 0 for conditional in (conditional_a, conditional_b) if conditional):
        return _verdict('red', '题给条件事件的概率为零，条件概率没有定义。', 'conditional_direction')
    if conditional_a and conditional_b and conditional_a.groups() == conditional_b.groups()[::-1] and a != b:
        ca = _moment_value('P', a[2:-1], facts)
        cb = _moment_value('P', b[2:-1], facts)
        if ca is None or cb is None:
            return _verdict('yellow', '交换条件会改变分母。请分别算两个条件概率。', 'conditional_direction')
        return _verdict('green' if ca == cb else 'red', f'SymPy 核对：两个条件概率分别为 {ca} 和 {cb}。',
                        None if ca == cb else 'conditional_direction', checked_value=ca)

    joint = re.fullmatch(r'P\(([A-Z])∩([A-Z])\)', a)
    if joint and conditional_b and set(joint.groups()) == set(conditional_b.groups()):
        probability = _expression(rhs, facts)
        marginal = values.get(f'P({conditional_b[2]})')
        if probability is not None and marginal is not None and 0 < marginal <= 1:
            expected = probability * marginal
            if _compare(expected, probability) is True:
                return _verdict('green', 'SymPy 核对：乘法公式在当前取值下给出的数值与右侧相同。')
            return _verdict('red', f'乘法公式漏乘条件事件的概率 {marginal}。SymPy 核对：交集概率为 {expected}。',
                            'conditional_multiplication', checked_value=expected, code_conclusion=f'{a}={expected}')
        return _verdict('yellow', '右侧只写了条件概率。请核对乘法公式还需要乘哪个边缘概率。', 'conditional_multiplication')
    product = re.fullmatch(r'P\(([A-Z])\)\*?P\(([A-Z])\)', b)
    if joint and product and sorted(joint.groups()) == sorted(product.groups()) and joint[1] != joint[2]:
        pair = tuple(sorted(joint.groups()))
        exact_joint, exact_product = _expression(lhs, facts), _expression(rhs, facts)
        if exact_product is None and all(f'P({event})' in values for event in pair):
            exact_product = values[f'P({pair[0]})'] * values[f'P({pair[1]})']
        if exact_joint is not None and exact_product is not None:
            if exact_joint == exact_product:
                return _verdict('green', 'SymPy 核对：交集概率等于两个边缘概率的乘积。')
            return _verdict('red', f'SymPy 核对：交集概率为 {exact_joint}，两边缘概率乘积为 {exact_product}。', 'conditional_multiplication',
                            checked_value=exact_joint, code_conclusion=f'P({pair[0]}∩{pair[1]})={exact_joint}')
        if pair in facts['independent'] and pair not in facts['disjoint']:
            return _verdict('green', '题设已给出这两个事件独立。')
        if pair in facts['dependent']:
            return _verdict('red', '题设说明两事件不独立，乘法公式应保留条件概率。', 'conditional_multiplication')
        return _verdict('yellow', '乘法公式应保留条件概率。请先说明这两个事件是否独立。', 'conditional_multiplication')
    return None

def _chebyshev(text, facts):
    # Recover the intended deviation even when a student closes the bars in the wrong place.
    line = re.sub(r'\s+', '', _line(text))
    if not line.startswith('P('):
        return None
    event, end = _inside(line, 2)
    if event is None or not (event.startswith('|') or event.startswith('abs(')):
        return None
    relation = re.match(r'(<=|>=|[≤≥<>])(.+)', line[end:])
    comparison = re.fullmatch(r'(.+?)(<=|>=|[≤≥<>])([^<>=≤≥]+)', event)
    if relation is None or comparison is None or not re.search(r'(?:D|Var)\(', relation[2]):
        return None
    deviation, event_operator, threshold = comparison.groups()
    if deviation.startswith('abs(') and deviation.endswith(')'):
        deviation = '|' + deviation[4:-1] + '|'
    broken_bars = deviation.count('|') != 2 or not deviation.endswith('|')
    interior = deviation.strip('|')
    center = re.fullmatch(r'(.+)-E\((.+)\)', interior)
    if broken_bars:
        term = interior.split('|', 1)[0]
    elif center:
        term = center[1]
    else:
        # A written numerical center can be distinguished using the spread's argument.
        variance = re.search(r'(?:D|Var)\(', relation[2])
        formula_term, _ = _inside(relation[2], variance.end())
        term = formula_term if formula_term and interior.startswith(formula_term + '-') else interior

    key = 'chebyshev_bound'
    epsilon = _expression(threshold, facts)
    sigma2 = _moment_value('D', term, facts)
    mean = _moment_value('E', term, facts)
    upper = event_operator[0] in '>≥'
    if epsilon is not None and (epsilon.free_symbols or epsilon <= 0):
        epsilon = None
    if sigma2 is not None and sigma2 < 0:
        sigma2 = None
    bound = sigma2 / epsilon ** 2 if sigma2 is not None and epsilon is not None else None
    bound = bound if upper or bound is None else 1 - bound
    name = '上界' if upper else '下界'
    correct = f'代码核对：切比雪夫{name}为 {bound}。' if bound is not None else None

    def result(status, reason):
        return _verdict(status, reason, key if status != 'green' else None, checked_value=bound, code_conclusion=correct)

    pairs = relation_pairs(line)
    if broken_bars:
        detail = '绝对值竖线没有成对包住整个离均值偏差，应写为 |Z−E(Z)|。'
        if bound is not None and len(pairs) > 1 and pairs[-1][1] == '=':
            claimed = _expression(pairs[-1][2], facts)
            if claimed is not None and not claimed.free_symbols and _compare(claimed, bound) is False:
                detail += f' 等号右侧的 {claimed} 也与题设不符，请回查上一行方差。'
                if upper and claimed > 1:
                    detail += ' 它超过 1，对概率没有约束。'
        return result('red', detail)
    if center:
        same_variable = verify_expression(term, center[2], facts)
        if same_variable and same_variable['status'] == 'red':
            return result('red', '绝对值中的中心应为同一随机变量的期望。')
        if _key(term) != _key(center[2]) and (not same_variable or same_variable['status'] != 'green'):
            return result('yellow', '需要确认中心与被测随机变量对应。')
    elif _key(interior) == _key(term):
        if mean is not None and mean != 0:
            return result('red', f'SymPy 核对：期望为 {mean}，绝对值应先减去该期望。')
        if mean is None:
            return result('yellow', '请确认绝对值内是否已减去均值或该均值是否为零。')
    else:
        written = _exact(interior[len(term) + 1:], facts['values'])
        if written is None or mean is None:
            return result('yellow', '请核对绝对值内的数值中心是否等于该变量的均值。')
        if _compare(written, mean) is not True:
            return result('red', f'SymPy 核对：期望为 {mean}，绝对值中的中心与它不同。')

    if (relation[1][0] in '<≤') != upper:
        return result('red', '切比雪夫不等式的尾概率是上界，区间内概率对应下界。')

    if not pairs:
        return None
    right = pairs[0][2]
    # Map the conventional threshold symbol to the threshold of this event.
    bindings = dict(facts['values'])
    if epsilon is not None:
        for variable in ('ε', 'eps', 'epsilon'):
            bindings.setdefault(variable, epsilon)
    elif re.fullmatch(r'[a-zA-Zα-ω][\w]{0,12}', threshold):
        positive_threshold = sp.Symbol('positive_threshold', positive=True)
        for variable in (threshold, 'ε', 'eps', 'epsilon'):
            bindings.setdefault(variable, positive_threshold)
    exact_facts = facts | {'values': bindings}
    evaluated = _expression(right, exact_facts)
    if bound is not None and evaluated is not None and not evaluated.free_symbols and _compare(evaluated, bound) is False:
        return result('red', '不等式右侧的方差项或阈值与离均值事件不符，分母应为阈值的平方。')
    # Also verify the bound's formula when variance or threshold is unknown.
    threshold_term = threshold if not re.search(r'(?<![\w])(?:ε|eps|epsilon)(?![\w])', right) or threshold in ('ε', 'eps', 'epsilon') else 'ε'
    correct_formula = f'D({term})/({threshold_term})^2'
    if not upper:
        correct_formula = '1-(' + correct_formula + ')'
    formal = _expression(correct_formula, exact_facts, True)
    written_formula = _expression(right, exact_facts, True)
    if formal is not None and written_formula is not None:
        if _compare(formal, written_formula) is False:
            return result('red', '切比雪夫界中的方差项必须除以阈值的平方。')
        symbols = formal.free_symbols | written_formula.free_symbols
        if symbols and all(str(symbol) == 'positive_threshold' or str(symbol).startswith('moment_D') for symbol in symbols):
            witness = {symbol: sp.Integer(2 if str(symbol) == 'positive_threshold' else 1) for symbol in symbols}
            first, second = formal.subs(witness), written_formula.subs(witness)
            if _valid(first) and _valid(second) and _compare(first, second) is False:
                return result('red', f'分母应为阈值的平方。SymPy 反例：阈值为 2、方差为 1 时，正确界为 {first}，所写界为 {second}。')
    for lhs, operator, rhs in pairs[1:]:
        if operator != '=':
            return None
        checked = verify_expression(lhs, rhs, exact_facts)
        if checked and checked['status'] == 'red':
            claimed = _expression(rhs, exact_facts)
            detail = '等号右侧与代入题设后的界不一致，请回查所用方差。'
            if upper and claimed is not None and not claimed.free_symbols and claimed > 1:
                detail += f' 所写上界 {claimed} 超过 1，对概率没有约束。'
            return result('red', detail)
        if checked is None:
            return None
    if bound is not None and (evaluated is not None or formal is not None and written_formula is not None):
        return result('green', 'SymPy 核对：偏差中心、界的方向及代入正确。')
    if formal is not None and written_formula is not None and _compare(formal, written_formula) is True:
        return result('green', '核对：离均值事件与不等式形式相符。')
    return None


def _special_rules(text, facts):
    clean = _line(text)
    compact = re.sub(r'\s+', '', clean)
    problem = facts['problem']
    given = re.split(r'求(?:证|解)?|试证', problem, maxsplit=1)[0]
    if re.search(r'(?:互斥|互不相容)(?:故|所以|因此|,|，|:|：)*(?:相互)?独立', compact):
        for first, second in facts['disjoint']:
            values = facts['values']
            p, q = values.get(f'P({first})'), values.get(f'P({second})')
            if p is not None and q is not None and p > 0 and q > 0:
                return _verdict('red', f'SymPy 核对：交集概率为零，两个边缘概率的乘积为 {p * q}。', 'event_independence')
        return _verdict('yellow', '互斥不能直接推出独立。请核对两事件概率及其乘积。', 'event_independence')

    if re.search(r'(?:Xbar|xbar|样本均值)', compact) and re.search(r'(?:σ/\(?n\)?|\(\(σ\)/\(n\)\))\)*$', compact):
        return _verdict('red', '样本均值的标准误为 σ/√n。把标准差除以 n 漏掉了根号。', 'clt_standard_error')
    if (any(family[0] == 'N' for family in facts['distributions'].values()) or '正态' in problem) and (
        re.search(r'\([^()]*(?:X-μ|Y-μ)[^()]*\)/\(?σ\^\(?2\)?\)*$', compact)
        or re.search(r'\(\((?:X-μ|Y-μ)\)/\(σ\^\(?2\)?\)\)\)*$', compact)
    ):
        return _verdict('red', '正态标准化分母应为标准差 σ，不是方差 σ²。', 'normal_standardization')

    if match := re.fullmatch(r'([A-Z])-([A-Z])(?:[~∼]|服从)N\([^,]+,([^()]+)\)', compact):
        a, b, written = match.groups()
        pair = tuple(sorted((a, b)))
        if pair in facts['independent'] and all(facts['distributions'].get(name, ('',))[0] == 'N' for name in pair):
            variances = [facts['distributions'][name][1][1] for name in (a, b)]
            if written in (f'{variances[0]}-{variances[1]}', f'{variances[1]}-{variances[0]}'):
                exact = _moment_value('D', a + '-' + b, facts)
                return _verdict('red', '独立正态变量之差的方差应相加。减号只出现在均值与线性组合系数中。',
                                'variance_additivity', checked_value=exact,
                                code_conclusion=f'D({a}-{b})={exact}' if exact is not None else None)

    if (match := re.fullmatch(rf'(?:p值|p)(?:={NUMBER})?(>=|<=|[><≥≤])α(?:={NUMBER})?(?:故|所以|因此|则|，|,)*?(不拒绝|接受|拒绝)(?:原假设|H_?0)', compact, re.I)):
        when_small = match[1][0] in '<≤'
        decision = match[2] == '拒绝'
        if decision != when_small:
            return _verdict('red', '比较 p 值与显著性水平 α 时，p≤α 才拒绝原假设。', 'p_value_definition')
        return None  # A correct decision direction alone does not verify the p value.

    # Check an explicitly written full-support density integral with safe bounds.
    if (match := re.fullmatch(r'(?:∫|\\int)_\{?([^{}]+?)\}?\^\{?([^{}]+?)\}?\s+(.+?)\s*d([a-z])\s*=\s*(.+)', clean)):
        if not re.search(r'概率密度|密度函数|归一', problem + text):
            return None
        lo, hi, body, variable, claimed = match.groups()
        lower, upper, fn, right = _exact(lo), _exact(hi), _compute(body), _exact(claimed)
        sym = sp.Symbol(variable, real=True)
        if lower is not None and upper is not None and fn is not None and right is not None and fn.free_symbols <= {sym} and fn.is_polynomial(sym):
            if abs(lower) <= 1000000 and abs(upper) <= 1000000:
                primitive = sp.integrate(fn, sym)
                expected = primitive.subs(sym, upper) - primitive.subs(sym, lower)
                if _compare(expected, right) is False:
                    return _verdict('red', f'SymPy 核对：密度积分为 {expected}，不是 {right}。', 'density_normalization',
                                    checked_value=expected, code_conclusion=f'密度积分 = {expected}')
                return _verdict('green', f'SymPy 核对：积分为 {expected}。', checked_value=expected)

    if (match := re.search(r'(?:总积分|积分|归一化条件)(?:为|=)([^,，。;；]+)', compact)) and re.search(r'\b密度|概率密度|密度函数|归一化', problem + text):
        integral = _exact(match[1], facts['values'])
        if integral is not None and integral != 1:
            return _verdict('red', f'概率密度在整个取值范围上的积分应为 1，此处写为 {integral}。', 'density_normalization')

    context = {'sample_size': facts['sample_size']}
    if '双侧' in problem or re.search(r'H_?\{?1\}?[:：].{0,24}(?:!=|≠)', _plain(problem)):
        context['alternative'] = 'two-sided'
    if re.search(r'方差(?:\s*\$?(?:\\sigma|σ)(?:\^\{?2\}?|²)?\$?\s*)?未知', given):
        context['variance_known'] = False
    elif re.search(r'方差(?:\s*\$?(?:\\sigma|σ)(?:\^\{?2\}?|²)?\$?\s*)?已知', given):
        context['variance_known'] = True
    if any(family[0] == 'N' for family in facts['distributions'].values()) or '正态' in given:
        context['population_normal'] = True
    if '无偏' in problem:
        context['unbiased'] = True
    elif '极大似然' in problem and context.get('population_normal'):
        context['variance_target'] = 'normal_mle'
    if re.search(r'Y(?:=|为)X\^\(?2\)?', _plain(problem).replace(' ', '')):
        context['transform'] = 'square'
        if facts['distributions'].get('X', ('',))[0] == 'N':
            context['support'] = 'both'
    if 'α' in facts['values']:
        context['alpha'] = str(facts['values']['α'])

    if (fd := re.fullmatch(r'F分布(?:的)?自由度(?:=|为)\(([^,]+),([^,]+)\)', compact, re.I)) and re.search(r'方差齐性|方差比|两个总体的方差|两个正态总体', problem):
        bindings = facts['values']
        counts = [bindings.get(f'n_{i}', bindings.get(f'n{i}')) for i in (1, 2)]
        if all(value is not None and value.is_Integer and value >= 2 for value in counts):
            degrees = [_exact(part, bindings) for part in fd.groups()]
            expected = [value - 1 for value in counts]
            if all(value is not None for value in degrees):
                status = 'yellow' if degrees in (expected, expected[::-1]) else 'red'
                reason = f'SymPy 核对：两组样本对应的自由度分别为 {expected[0]}、{expected[1]}。顺序需与方差比的分子、分母一致。'
                return _verdict(status, reason, 'wrong_degrees_of_freedom')

    pairs = relation_pairs(clean)
    lhs, rhs = pairs[0][::2] if pairs else ('', '')
    detected, hints = _detect_statistics(clean, lhs, rhs)
    if not detected and _key(lhs) in ('S^2', 's^2'):
        formula = _key(rhs)
        if re.search(r'(?:∑|Σ|\\sum)', formula) and re.search(r'(?:Xbar|xbar)', formula) and re.search(r'/(?:n|\(n\))\)*$|\}\{n\}$', formula):
            detected, hints = 'sample_variance_n', {'denominator': 'n'}
    if not detected:
        detected, hints = _detect_phase5(clean, lhs, rhs, context)
    if not detected and re.search(r'(?:t|χ\^\(?2\)?|F)分布.{0,4}自由度', compact, re.I):
        degree = re.search(r'自由度(?:=|为)(n(?:-1)?|\d+)$', compact)
        if degree and re.search(r'样本方差|单样本|样本均值', problem) and not re.search(r'F分布', compact):
            detected, hints = 'wrong_degrees_of_freedom', {'used_df': degree[1]}
    if detected == 'wrong_degrees_of_freedom' and not re.search(r'样本方差|单样本|样本均值|正态总体|均值置信区间', problem):
        return None
    if detected in ('sample_variance_n', 'wrong_degrees_of_freedom', 'unknown_variance_z'):
        result = _statistics_rule(detected, hints, context)
    elif detected in ('transform_branches', 'inverse_jacobian', 'extrema_event'):
        result = _distribution_rule(detected, hints, context)
    elif detected in ('test_critical_tail', 'test_error_type', 'p_value_definition'):
        result = _test_rule(detected, hints, context)
    else:
        return None
    if result['status'] != 'unverified':
        return result | {'audit_source': 'extended_symbolic', 'textbook_query': TEXTBOOK.get(result.get('error_code'))}
    return None


def _balanced(text):
    stack = []
    for char in text:
        if char in '([{':
            stack.append(char)
        elif char in ')]}':
            if not stack or stack.pop() != {')': '(', ']': '[', '}': '{'}[char]:
                return False
    return not stack


def _odd_absolute_bars(text):
    conditionals = 0
    for call in re.finditer(r'\bP\(', text):
        event, _ = _inside(text, call.end())
        if event is None:
            continue
        before, separator, given = event.rpartition('|')
        if separator and before and re.fullmatch(r'[A-Z][\w∩∪=<>≤≥+\-]*', given.strip()):
            conditionals += 1
    return (text.count('|') - conditionals) % 2


def audit_step(text, facts):
    text = _line(text)
    if not text or not re.search(r'[=≤≥<>∼~]|(?:概率|方差|归一|检验|互斥|自由度|服从|置信区间)', text):
        return None
    chebyshev = _chebyshev(text, facts)
    if chebyshev:
        return chebyshev
    if not _balanced(text) and re.search(r'[=≤≥<>]', text):
        return _verdict('red', '公式中的括号未成对闭合。', 'notation_mismatch')
    if _odd_absolute_bars(text):
        return _verdict('red', '绝对值竖线未成对闭合。', 'notation_mismatch')
    special = _special_rules(text, facts)
    if special:
        return special

    pairs = relation_pairs(text)
    results = []
    for index, (left, op, right) in enumerate(pairs, start=1):
        result = None
        if op == '=':
            result = _moment_pair(left, right, facts) or _probability_pair(left, right, facts) or verify_expression(left, right, facts)
        else:
            lhs, rhs = _expression(left, facts), _expression(right, facts)
            if rhs is not None and not rhs.free_symbols and re.fullmatch(r'P\(.+\)', _key(left)):
                impossible = ((op in ('>', '>=', '≥') and (rhs > 1 or op == '>' and rhs == 1))
                              or (op in ('<', '<=', '≤') and (rhs < 0 or op == '<' and rhs == 0)))
                if impossible:
                    return _verdict('red', '该不等式与概率必须处在 [0,1] 的条件冲突。', 'probability_bound')
            if lhs is not None and rhs is not None and not (lhs.free_symbols or rhs.free_symbols):
                valid = {'≤': sp.Le, '<=': sp.Le, '≥': sp.Ge, '>=': sp.Ge, '<': sp.Lt, '>': sp.Gt}[op](lhs, rhs)
                result = _verdict('green' if valid else 'red', f'SymPy 核对：左侧为 {lhs}，右侧为 {rhs}。',
                                  None if valid else 'algebra_mismatch', checked_value=lhs)
        if result:
            if result['status'] == 'red':
                if len(pairs) > 1:
                    result['reason'] = f'第 {index} 段（{left} {op} {right}）：{result["reason"]}'
                return result
        results.append(result)
    warning = next((result for result in results if result and result['status'] == 'yellow'), None)
    if warning:
        return warning
    if results and all(result and result['status'] == 'green' for result in results):
        if len(results) == 1:
            return results[0]
        return results[0] | {'reason': '连等式逐段核对通过。' if all(op == '=' for _, op, _ in pairs) else '等式与不等式各段均核对通过。'}
    return None
