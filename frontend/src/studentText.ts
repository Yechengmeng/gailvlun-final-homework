const terms: Record<string, string> = {
  题设支持集: '题目给定的取值范围', 题设支持: '题目给定的取值范围', 支持集: '取值范围', 支撑集: '取值范围',
  原像分支: '对应的几个 X 区间', 逆分支: '对应的解', 像区间: 'Y 的取值范围', 原像: '对应的 X 取值区间',
  边际概率: '边缘概率', 边际密度: '边缘密度', 真阳性质量: '真阳性概率', 概率质量: '概率值',
  条件化: '取条件概率', 标称置信水平: '给定的置信水平', 名义置信水平: '给定的置信水平',
  反事实对照: '错解公式对比', 反事实: '错解公式对比', 'Wilson 95% 区间': '模拟 95% 波动区间',
  'Wilson 区间': '模拟波动区间', 'Beta 后验密度': '掌握度估计曲线', 'Beta 后验': '掌握度估计',
  'Brier 分数': '把握度校准误差', 'Shapiro-Wilk 正态性检验': '正态性检查', 'Levene 方差齐性检验': '方差相等检查',
  方差齐性: '方差是否相等',
}
const termPattern = new RegExp(Object.keys(terms).sort((left, right) => right.length - left.length).join('|'), 'g')

export function studentText(text: string) {
  return text.replace(termPattern, (term) => terms[term])
}
