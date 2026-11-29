import assert from 'node:assert/strict'
import { test } from 'node:test'
import { parseMath } from '../frontend/src/math-format.js'

function formulas(text) {
  return parseMath(text).filter((piece) => typeof piece !== 'string')
}

test('textbook numbers and percentages stay in the prose font', () => {
  const source = '原书例 2.3.2。令 A 为患病、B 为检测阳性。患病率 0.1%，灵敏度 95%，假阳性率 0.2%。'
  assert.deepEqual(formulas(source).map(({ raw }) => raw), ['A', 'B'])
  assert.equal(formulas('样本有 8 个，均值为 12.1，比例是 0.1%, 95%。').length, 0)
  assert.equal(parseMath(source).map((piece) => typeof piece === 'string' ? piece : piece.raw).join(''), source)
})

test('variables and expressions still render, including explicitly delimited numbers', () => {
  const source = '随机变量 X、Y，样本量 n、均值 μ、标准差 σ。算 X + Y、1/2、F_Y(y)=P(X<=sqrt(y))。明确排版 $95\\%$。'
  assert.deepEqual(formulas(source).map(({ raw }) => raw), [
    'X', 'Y', 'n', 'μ', 'σ', 'X + Y', '1/2', 'F_Y(y)=P(X<=sqrt(y))', '$95\\%$',
  ])
  assert.deepEqual(formulas(String.raw`\(8\) 与 \[\frac{1}{2}\]`).map(({ display }) => display), [false, true])
})
