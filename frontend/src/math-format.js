// Shared text-to-math formatting for React and offline PDF export.
const explicitMath = /(?<!\\)\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|(?<![\\$])\$(?!\$)((?:\\.|[^$\\\n])+)\$(?!\$)|\\\(([^\n]+?)\\\)/g;
const lex = /[A-Za-z]+|(?:\d+(?:\.\d+)?|\.\d+)|<=|>=|!=|==|\*\*|['′″‴]+|[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+|[₀₁₂₃₄₅₆₇₈₉₊₋]+|[^\S\r\n]+|\p{Script=Han}|[\s\S]/gu;
const functions = {
    sqrt: '\\sqrt', exp: '\\exp', log: '\\log', ln: '\\ln', min: '\\min', max: '\\max',
    sin: '\\sin', cos: '\\cos', tan: '\\tan', Var: '\\operatorname{Var}', Cov: '\\operatorname{Cov}',
};
const symbols = {
    α: '\\alpha ', β: '\\beta ', λ: '\\lambda ', μ: '\\mu ', σ: '\\sigma ', θ: '\\theta ',
    ρ: '\\rho ', π: '\\pi ', Φ: '\\Phi ', φ: '\\phi ', χ: '\\chi ', '∞': '\\infty ',
    '−': '-', '≤': '\\le ', '<=': '\\le ', '≥': '\\ge ', '>=': '\\ge ', '!=': '\\ne ',
    '≠': '\\ne ', '≈': '\\approx ', '∼': '\\sim ', '~': '\\sim ', '×': '\\times ', '*': '\\cdot ',
    '·': '\\cdot ', '±': '\\pm ', '⇒': '\\Rightarrow ', '↔': '\\leftrightarrow ', '→': '\\to ',
    '∩': '\\cap ', '∪': '\\cup ', '∈': '\\in ', '∉': '\\notin ', '%': '\\%', '∣': '\\mid ',
};
const pairs = { '(': ')', '[': ']', '{': '}' };
const binary = new Set(['=', '==', '<', '>', '<=', '>=', '!=', '+', '-', '/', '|', '∣', '~', '*',
    '−', '≤', '≥', '≠', '≈', '∼', '×', '·', '±', '⇒', '↔', '→', '∩', '∪', '∈', '∉', ',']);
const valueToken = /^(?:[A-Za-z]|(?:\d+(?:\.\d+)?|\.\d+)|[αβλμσθρπΦφχ∞])$/;
const superScripts = '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻';
const subScripts = '₀₁₂₃₄₅₆₇₈₉₊₋';
const scriptValues = '0123456789+-';
const han = /^\p{Script=Han}$/u;
function nextToken(tokens, index) {
    while (tokens[index] && /^[^\S\r\n]+$/.test(tokens[index].value))
        index++;
    return index;
}
function formulaParts(tokens, start, depth = 0, condition = false) {
    const pieces = [];
    let end = start;
    let absolute = false;
    if (depth > 18)
        return { latex: '', end };
    function group(index, useHan) {
        const opening = tokens[index]?.value;
        const closing = Object.hasOwn(pairs, opening) ? pairs[opening] : undefined;
        if (!closing)
            return;
        const nested = formulaParts(tokens, index + 1, depth + 1, useHan);
        const closeIndex = nextToken(tokens, nested.end);
        if (!nested.latex || tokens[closeIndex]?.value !== closing)
            return;
        const delimit = (side) => side === '{' || side === '}' ? '\\' + side : side;
        return { latex: delimit(opening) + nested.latex + delimit(closing), inner: nested.latex, end: closeIndex + 1 };
    }
    function value(index, readScripts = true) {
        const token = tokens[index]?.value;
        if (!token)
            return;
        const operator = Object.hasOwn(functions, token) ? functions[token] : undefined;
        const argumentAt = nextToken(tokens, index + 1);
        const argument = operator || token === '√' ? group(argumentAt, condition) : undefined;
        let atom = group(index, condition);
        if (argument && (token === 'sqrt' || token === '√')) {
            atom = { latex: '\\sqrt{' + argument.inner + '}', end: argument.end };
        }
        else if (argument) {
            atom = { latex: operator + argument.latex, end: argument.end };
        }
        else if (token === '√' && valueToken.test(tokens[argumentAt]?.value ?? '')) {
            const radicand = tokens[argumentAt].value;
            atom = { latex: '\\sqrt{' + (symbols[radicand] ?? radicand) + '}', end: argumentAt + 1 };
        }
        if (!atom && (valueToken.test(token) || /^[A-Z]{2}$/.test(token))) {
            atom = { latex: symbols[token] ?? token, end: index + 1 };
        }
        if (!atom && condition && han.test(token)) {
            let end = index + 1;
            while (end < tokens.length && han.test(tokens[end].value))
                end++;
            atom = { latex: '\\text{' + tokens.slice(index, end).map(({ value }) => value).join('') + '}', end };
        }
        if (!atom)
            return;
        if (!readScripts)
            return atom;
        let position = nextToken(tokens, atom.end);
        while (tokens[position]) {
            const mark = tokens[position].value;
            const unicode = superScripts.includes(mark[0]) ? superScripts : subScripts.includes(mark[0]) ? subScripts : undefined;
            if (position === atom.end && /^['′″‴]+$/.test(mark) && !/^[A-Za-z]/.test(tokens[position + 1]?.value ?? '')) {
                atom = { latex: atom.latex + mark.replaceAll('′', "'").replaceAll('″', "''").replaceAll('‴', "'''"), end: position + 1 };
            }
            else if (unicode) {
                const content = [...mark].map((part) => scriptValues[unicode.indexOf(part)]).join('');
                atom = { latex: atom.latex + (unicode === subScripts ? '_' : '^') + '{' + content + '}', end: position + 1 };
            }
            else {
                if (!['_', '^', '**'].includes(mark))
                    break;
                const script = value(nextToken(tokens, position + 1), false);
                if (!script)
                    break;
                atom = { latex: atom.latex + (mark === '_' ? '_' : '^') + '{' + (script.inner ?? script.latex) + '}', end: script.end };
            }
            position = nextToken(tokens, atom.end);
        }
        if (/^[PEDNUBFfXgGhqtZΦφ]$/.test(token) && /^[([]$/.test(tokens[position]?.value ?? '')) {
            const call = group(position, condition || /^[PED]$/.test(token));
            if (call)
                atom = { latex: atom.latex + call.latex, end: call.end };
        }
        if (tokens[atom.end]?.value === '%')
            return { latex: atom.latex + '\\%', end: atom.end + 1 };
        return atom;
    }
    for (let at = nextToken(tokens, end); at < tokens.length; at = nextToken(tokens, end)) {
        const atom = value(at);
        if (atom) {
            pieces.push({ ...atom, kind: 'value' });
            end = atom.end;
            continue;
        }
        const symbol = tokens[at].value;
        const previous = pieces.at(-1);
        if (symbol === '/' && previous?.kind === 'value') {
            const denominator = value(nextToken(tokens, at + 1));
            if (!denominator)
                break;
            pieces.pop();
            pieces.push({ latex: '\\frac{' + (previous.inner ?? previous.latex) + '}{' + (denominator.inner ?? denominator.latex) + '}', kind: 'value', end: denominator.end });
            end = denominator.end;
            continue;
        }
        const bar = symbol === '|' || symbol === '∣';
        const unary = ['+', '-', '−', '±'].includes(symbol);
        if ((!previous && !unary && !bar) || !binary.has(symbol))
            break;
        const conditional = bar && condition && !absolute && previous?.kind === 'value';
        if (bar && !conditional)
            absolute = !absolute;
        pieces.push({ latex: bar ? conditional ? '\\mid ' : '|' : symbols[symbol] ?? symbol, kind: 'operator', end: at + 1 });
        end = at + 1;
    }
    while (pieces.at(-1)?.kind === 'operator' && pieces.at(-1)?.latex !== '|') {
        pieces.pop();
    }
    if (!pieces.some((part) => part.kind === 'value'))
        return { latex: '', end: start };
    return { latex: pieces.map((part) => part.latex).join(''), end: pieces.at(-1).end };
}
function inlineText(text, offset, block = false) {
    const tokens = [...text.matchAll(lex)].map((match) => ({ value: match[0], from: match.index }));
    const result = [];
    let end = 0;
    for (let start = 0; start < tokens.length; start++) {
        const from = tokens[start].from;
        if (from < end || /^\s+$/.test(tokens[start].value))
            continue;
        const parsed = formulaParts(tokens, start);
        if (parsed.end === start)
            continue;
        const to = tokens[parsed.end]?.from ?? text.length;
        const raw = text.slice(from, to);
        const besideProse = /^\s*\p{Script=Han}/u.test(text.slice(to)) || /\p{Script=Han}\s*$/u.test(text.slice(end, from));
        const nextVariable = end > 0 && /^[\s、，,]+$/u.test(text.slice(end, from));
        const math = /[=_^<>~\/|∣∼≤≥≠≈∩∪∈∉⇒↔→×±√⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉]/.test(raw) ||
            /(?:^|[^A-Za-z])(?:[A-Za-z]+|√|Φ|φ)['′″‴]*\s*[([]/.test(raw) ||
            /[\dA-Za-z]\s*[+\-−*·]\s*[\dA-Za-z]/.test(raw) ||
            /^[\p{Script=Greek}∞]$/u.test(raw) ||
            (/^[A-Za-z](?:\s*,\s*[A-Za-z])*$/.test(raw) && (besideProse || nextVariable));
        if (!math) {
            start = parsed.end - 1;
            continue;
        }
        const standalone = block && !text.slice(0, from).trim() && !text.slice(to).trim();
        result.push(text.slice(end, from), { latex: parsed.latex, raw, display: standalone, start: offset + from });
        end = to;
        start = parsed.end - 1;
    }
    result.push(text.slice(end));
    return result;
}
export function parseMath(text, block = false) {
    const pieces = [];
    let end = 0;
    for (const match of text.matchAll(explicitMath)) {
        pieces.push(...inlineText(text.slice(end, match.index), end));
        const latex = match[1] ?? match[2] ?? match[3] ?? match[4];
        const standalone = block && text.trim() === match[0];
        pieces.push({ latex: latex.trim(), raw: match[0], display: standalone || match[1] !== undefined || match[2] !== undefined, start: match.index });
        end = match.index + match[0].length;
    }
    pieces.push(...inlineText(text.slice(end), end, block && end === 0));
    return pieces;
}
