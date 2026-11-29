import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import type { EChartsCoreOption } from 'echarts/core'
import type { CustomSeriesOption } from 'echarts/charts'
import { MathText } from './MathText'
import { Segmented } from './workbench-ui'
import { studentText } from './studentText'
import './tools-panel.css'

const LazyChart = lazy(() => import('./ToolChart'))

const teal = '#23a79a'
const orange = '#d4773b'
const gray = '#81818b'
const digits = new Intl.NumberFormat('zh-CN', { maximumSignificantDigits: 8 })
const percentages = new Intl.NumberFormat('zh-CN', { style: 'percent', maximumFractionDigits: 4 })
const date = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'medium', timeStyle: 'short' })

function num(value: number | null | undefined) {
  return value == null ? '—' : digits.format(value)
}

function percent(value: number | null | undefined) {
  return value == null ? '—' : percentages.format(value)
}

function range(values: number[] | null | undefined, format = percent) {
  return values?.length === 2 ? `${format(values[0])}–${format(values[1])}` : '—'
}

type Load<T> = { data?: T; error?: string }

function useRemote<T>(url?: string, body?: string, delay = 0, revision = 0): Load<T> {
  const [result, setResult] = useState<Load<T> & { key: string }>({ key: '' })
  const key = JSON.stringify([url, body, revision])
  useEffect(() => {
    if (!url) return
    const controller = new AbortController()
    async function request(target: string) {
      try {
        const response = await fetch(target, {
          signal: controller.signal,
          ...(body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body }),
        })
        const data = await response.json()
        if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请检查输入后重试。')
        if (!controller.signal.aborted) setResult({ key, data })
      } catch (error) {
        if (!controller.signal.aborted) {
          const message = error instanceof Error && !(error instanceof SyntaxError || error instanceof TypeError)
            ? error.message : '暂时无法读取结果，请检查服务后重试。'
          setResult({ key, error: message })
        }
      }
    }
    const timer = window.setTimeout(() => void request(url), delay)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [url, body, delay, key])
  return result.key === key ? result : {}
}

function RemoteState({ error, loading }: { error?: string; loading: string }) {
  return error ? <p className="tool-error" role="alert"><MathText text={error} /></p> : <p className="tool-note" role="status">{loading}</p>
}

function Metrics({ children }: { children: ReactNode }) {
  return <dl className="tool-metrics">{children}</dl>
}

function Metric({ label, children }: { label: string; children: ReactNode }) {
  return <div><dt>{studentText(label)}{label.startsWith('Wilson') && <small className="tech-note">Wilson 区间</small>}
    {label === 'Brier 分数' && <small className="tech-note">Brier 分数</small>}</dt><dd>{children}</dd></div>
}

function Chart({ option, description, tall = false }: { option: EChartsCoreOption; description: string; tall?: boolean }) {
  return <Suspense fallback={<p className="tool-note" role="status">正在加载图表…</p>}>
    <LazyChart option={option} description={description} tall={tall} />
  </Suspense>
}

function chartBase() {
  return {
    animation: false,
    color: [teal, orange],
    grid: { left: 54, right: 23, top: 35, bottom: 58 },
    textStyle: { fontSize: 11 },
    legend: { bottom: 0, textStyle: { fontSize: 11 } },
  }
}

function probabilityAxis(name: string, vertical = false) {
  return {
    type: 'value', name, min: 0, max: 1, splitNumber: 4,
    nameLocation: vertical ? 'end' : 'middle', nameGap: vertical ? 15 : 28,
    axisLabel: { formatter: (value: number) => percent(value) },
  }
}

function probabilityTooltip(items: unknown) {
  const points = Array.isArray(items) ? items : [items]
  return points.filter((point) => Array.isArray(point?.value)).map(({ seriesName, value }) => (
    `${seriesName} ${percent(value[1])}`
  )).join('<br>')
}

function line(name: string, data: [number, number | null][], dashed = false) {
  return { type: 'line', name, data, showSymbol: data.length === 1, lineStyle: { width: 2, type: dashed ? 'dashed' : 'solid' } }
}

type QuantileResponse = {
  critical_values: number[] | null
  probabilities: { cdf: number; upper: number; two: number } | null
  probability: number | null
}

export function QuantilePanel() {
  const [distribution, setDistribution] = useState('z')
  const [operation, setOperation] = useState('critical')
  const [side, setSide] = useState('upper')
  const [alpha, setAlpha] = useState('0.05')
  const [statistic, setStatistic] = useState('1.96')
  const [df, setDf] = useState('7')
  const [df1, setDf1] = useState('5')
  const [df2, setDf2] = useState('10')
  const [request, setRequest] = useState<{ body: string; revision: number }>()
  const critical = operation === 'critical'
  const value = critical ? alpha : statistic
  const body = JSON.stringify({
    distribution, operation, side, value: Number(value),
    ...(distribution === 't' || distribution === 'chi2' ? { df: Number(df) } : {}),
    ...(distribution === 'f' ? { df1: Number(df1), df2: Number(df2) } : {}),
  })
  const active = request?.body === body
  const result = useRemote<QuantileResponse>(active ? '/api/tools/quantile' : undefined, body, 0, request?.revision)

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setRequest((previous) => ({ body, revision: (previous?.revision ?? 0) + 1 }))
  }

  return (
    <div className="tool-panel">
      <h3>分位数计算器</h3>
      <form className="tool-form" onSubmit={submit}>
        <label>分布<select value={distribution} onChange={(event) => setDistribution(event.target.value)}>
          <option value="z">Z（标准正态分布）</option><option value="t">t 分布</option>
          <option value="chi2">χ² 分布</option><option value="f">F 分布</option>
        </select></label>
        <label>计算类型<select value={operation} onChange={(event) => setOperation(event.target.value)}>
          <option value="critical">由概率求临界值</option><option value="cdf">由统计量求概率（CDF）</option>
        </select></label>
        <label>尾部<select value={side} onChange={(event) => setSide(event.target.value)}>
          <option value="upper">右尾</option><option value="lower">左尾</option><option value="two">双尾</option>
        </select></label>
        <label>{critical ? '尾部概率' : '统计量'}<input type="number" required step="any" value={value}
          min={critical ? 0 : undefined} max={critical ? 1 : undefined}
          onChange={(event) => (critical ? setAlpha : setStatistic)(event.target.value)} /></label>
        {(distribution === 't' || distribution === 'chi2') && (
          <label>自由度<input type="number" required min="1" max="2147483647" step="1" value={df} onChange={(event) => setDf(event.target.value)} /></label>
        )}
        {distribution === 'f' && <>
          <label>分子自由度<input type="number" required min="1" max="2147483647" step="1" value={df1} onChange={(event) => setDf1(event.target.value)} /></label>
          <label>分母自由度<input type="number" required min="1" max="2147483647" step="1" value={df2} onChange={(event) => setDf2(event.target.value)} /></label>
        </>}
        <button type="submit" className="jump">计算</button>
      </form>
      {side === 'two' && <p className="tool-note">{critical ? '双尾平分输入的总尾部概率。' : '等尾双侧概率取较小尾部概率的两倍。'}</p>}
      {active && (result.data ? (
        <div className="tool-results" aria-live="polite">
          {result.data.critical_values && <Metrics>
            {result.data.critical_values.map((value, index, values) => (
              <Metric key={index} label={values.length === 1 ? '临界值' : index === 0 ? '左侧临界值' : '右侧临界值'}>{num(value)}</Metric>
            ))}
          </Metrics>}
          {result.data.probabilities && <>
            <strong>{side === 'upper' ? '右尾概率' : side === 'lower' ? '左尾概率' : '双尾概率'} {num(result.data.probability)}</strong>
            <Metrics>
              <Metric label="左尾 P(X ≤ x)">{num(result.data.probabilities.cdf)}</Metric>
              <Metric label="右尾 P(X > x)">{num(result.data.probabilities.upper)}</Metric>
              <Metric label="等尾双侧概率">{num(result.data.probabilities.two)}</Metric>
            </Metrics>
          </>}
        </div>
      ) : <RemoteState error={result.error} loading="正在计算…" />)}
    </div>
  )
}

type Lab = 'bayes' | 'monty-hall' | 'ci-coverage' | 'power' | 'distribution'
export type LabPreset = { lab: Lab; params: Record<string, number | boolean | string>; requestId: number }

const labNames: Record<Lab, string> = {
  bayes: '贝叶斯更新', 'monty-hall': '三门问题', 'ci-coverage': '置信区间覆盖',
  power: '假设检验两类错误与功效曲线', distribution: '函数变换与极值',
}
const bayesDefault = { prior: 0.001, sensitivity: 0.95, false_positive_rate: 0.002, n_trials: 50000, seed: 20261128, compare: false }
type BayesInput = typeof bayesDefault
type MontyInput = { rule: 'informed' | 'random_goat'; n_trials: number; seed: number }
const montyDefault: MontyInput = { rule: 'informed', n_trials: 5000, seed: 20261128 }
type CoverageInput = { n: number; confidence: number; variance_known: boolean; counterfactual: 'none' | 'z' | 'wrong_df' | 'biased_variance'; seed: number; mean: number; sigma: number }
const ciDefault: CoverageInput = { n: 8, confidence: 0.95, variance_known: false, counterfactual: 'z', seed: 20261128, mean: 0, sigma: 1 }
type PowerInput = { n: number; alpha: number; effect: number; alternative: 'two-sided' | 'greater' | 'less'; compare: boolean; sigma_known: boolean }
const powerDefault: PowerInput = { n: 25, alpha: .05, effect: .4, alternative: 'two-sided', compare: true, sigma_known: true }
type DistributionInput = { case: 'square_transform' | 'exponential_extrema'; threshold: number; rate: number; n: number; statistic: 'min' | 'max'; n_trials: number; seed: number }
const distributionDefault: DistributionInput = { case: 'square_transform', threshold: 1, rate: 1, n: 2, statistic: 'min', n_trials: 50000, seed: 20261128 }

function withPreset<T extends Record<string, number | boolean | string>>(defaults: T, params: LabPreset['params']): T {
  const result = { ...defaults }
  for (const key of Object.keys(defaults) as (keyof T & string)[]) {
    const value = params[key]
    if (typeof value === typeof defaults[key]) result[key] = value as T[typeof key]
  }
  return result
}

export function LabsPanel({ preset }: { preset?: LabPreset }) {
  const [lab, setLab] = useState<Lab>(preset?.lab ?? 'bayes')
  const [bayes, setBayes] = useState(bayesDefault)
  const [monty, setMonty] = useState(montyDefault)
  const [ci, setCi] = useState(ciDefault)
  const [power, setPower] = useState(powerDefault)
  const [distribution, setDistribution] = useState(distributionDefault)
  const [applied, setApplied] = useState<number>()

  useEffect(() => {
    if (!preset || preset.requestId === applied) return
    setLab(preset.lab)
    if (preset.lab === 'bayes') setBayes(withPreset(bayesDefault, preset.params))
    if (preset.lab === 'monty-hall') setMonty(withPreset(montyDefault, preset.params))
    if (preset.lab === 'ci-coverage') setCi(withPreset(ciDefault, preset.params))
    if (preset.lab === 'power') setPower(withPreset(powerDefault, preset.params))
    if (preset.lab === 'distribution') setDistribution(withPreset(distributionDefault, preset.params))
    setApplied(preset.requestId)
  }, [preset, applied])

  return (
    <div className="tool-panel">
      <div className="tool-picker"><Segmented items={(Object.keys(labNames) as Lab[])
        .filter((id) => id !== 'distribution' || preset?.lab === id).map((id) => ({ id, title: labNames[id] }))}
        value={lab} onChange={setLab} label="选择实验" prefix="lab" /></div>
      <div id="lab-panel" role="tabpanel" aria-labelledby={`lab-${lab}`}>
      <h3>{labNames[lab]}</h3>
      {lab === 'bayes' && <BayesLab input={bayes} onChange={setBayes} />}
      {lab === 'monty-hall' && <MontyLab input={monty} onChange={setMonty} />}
      {lab === 'ci-coverage' && <CoverageLab input={ci} onChange={setCi} />}
      {lab === 'power' && <PowerLab input={power} onChange={setPower} />}
      {lab === 'distribution' && <DistributionLab input={distribution} onChange={setDistribution} />}
      </div>
    </div>
  )
}

function NumberInput({ label, value, change, min, max, step = 1 }: {
  label: string; value: number; change: (value: number) => void; min?: number; max?: number; step?: number | 'any'
}) {
  return <label>{label}<input type="number" required min={min} max={max} step={step}
    value={Number.isFinite(value) ? value : ''} onChange={(event) => change(event.target.valueAsNumber)} /></label>
}

function Slider({ label, value, change, min = 0, max = 1, step = 0.0001, format = percent }: {
  label: string; value: number; change: (value: number) => void; min?: number; max?: number; step?: number
  format?: (value: number) => string
}) {
  const position = Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : min
  return <label className="tool-slider">
    <span>{label}<span aria-hidden="true">{format(position)}</span></span>
    <input type="range" min={min} max={max} step={step} value={position} aria-label={label} aria-valuetext={format(position)}
      onChange={(event) => change(event.target.valueAsNumber)} />
  </label>
}

function validInteger(value: number, min: number, max: number) {
  return Number.isSafeInteger(value) && value >= min && value <= max
}

type BayesResult = {
  natural_frequencies: { total: number; true_positive: number; false_positive: number; true_negative: number; false_negative: number }
  posterior: number
  counterfactual_posterior: number | null
  verification: {
    badge: string; N: number; n_eff: number; estimate?: number | null; wilson_95: number[] | null; wilson_width: number | null
    width_limit?: number; needed_n_eff?: number; needed_N?: number; conflict_review?: string[]; limitation?: string
    parameters?: { prior: number }
  }
  curve: { prior: number[]; correct: (number | null)[]; incorrect: (number | null)[] | null }
}

function BayesLab({ input, onChange }: { input: BayesInput; onChange: (input: BayesInput) => void }) {
  const valid = validInteger(input.n_trials, 1, 5_000_000) && validInteger(input.seed, 0, Number.MAX_SAFE_INTEGER)
  const result = useRemote<BayesResult>(valid ? '/api/labs/bayes' : undefined, JSON.stringify(input), 180)
  const data = result.data
  const chart = useMemo(() => {
    if (!data) return null
    const { prior, correct, incorrect } = data.curve
    const currentPrior = data.verification.parameters?.prior
    const withCurrentPoint = (values: (number | null)[], current: number | null): [number, number | null][] => {
      const points: [number, number | null][] = prior.map((value, index) => [value, values[index]])
      if (currentPrior !== undefined && !prior.includes(currentPrior)) {
        points.push([currentPrior, current])
        points.sort(([first], [second]) => first - second)
      }
      return points
    }
    return {
      ...chartBase(), tooltip: { trigger: 'axis', formatter: probabilityTooltip },
      xAxis: probabilityAxis('先验概率'), yAxis: probabilityAxis('后验概率', true),
      series: [line('正确规则', withCurrentPoint(correct, data.posterior)),
        ...(incorrect ? [line('误把重复报警当独立', withCurrentPoint(incorrect, data.counterfactual_posterior), true)] : [])],
    }
  }, [data])
  const frequencies = data?.natural_frequencies
  const verification = data?.verification

  return <>
    <div className="tool-form">
      <Slider label="先验概率" value={input.prior} change={(prior) => onChange({ ...input, prior })} />
      <Slider label="灵敏度" value={input.sensitivity} change={(sensitivity) => onChange({ ...input, sensitivity })} />
      <Slider label="假阳性率" value={input.false_positive_rate} change={(false_positive_rate) => onChange({ ...input, false_positive_rate })} />
      <NumberInput label="试验次数 N" value={input.n_trials} min={1} max={5_000_000} change={(n_trials) => onChange({ ...input, n_trials })} />
      <Slider label="调整试验次数 N" value={input.n_trials} min={1} max={200_000} step={1} format={num} change={(n_trials) => onChange({ ...input, n_trials })} />
      <NumberInput label="随机种子" value={input.seed} min={0} max={Number.MAX_SAFE_INTEGER} change={(seed) => onChange({ ...input, seed })} />
      <label className="tool-check"><input type="checkbox" checked={input.compare} onChange={(event) => onChange({ ...input, compare: event.target.checked })} />对照把重复报警当独立</label>
    </div>
    {!valid && <p className="tool-error" role="alert">试验次数需在 1 至 5,000,000 之间，种子需为非负整数。</p>}
    {valid && (!data ? <RemoteState error={result.error} loading="正在抽样并计算后验概率…" /> : <>
      <section className="tool-results" aria-label="贝叶斯计算结果">
        <Metrics>
          <Metric label="理论后验概率">{percent(data.posterior)}</Metric>
          {data.counterfactual_posterior != null && <Metric label="错误规则后验概率">{percent(data.counterfactual_posterior)}</Metric>}
          <Metric label="模拟后验概率">{percent(verification?.estimate)}</Metric>
        </Metrics>
        {chart && <Chart option={chart} description="贝叶斯后验概率随先验概率变化。对照开启时，虚线表示把重复报警当独立的错误规则。" />}
      </section>
      {frequencies && <section className="tool-section">
        <h4>自然频数（按每 {num(frequencies.total)} 个对象的概率换算）</h4>
        <table className="tool-table">
          <thead><tr><th scope="col">实际状态</th><th scope="col">检测阳性</th><th scope="col">检测阴性</th></tr></thead>
          <tbody>
            <tr><th scope="row">有目标事件</th><td>{num(frequencies.true_positive)}</td><td>{num(frequencies.false_negative)}</td></tr>
            <tr><th scope="row">无目标事件</th><td>{num(frequencies.false_positive)}</td><td>{num(frequencies.true_negative)}</td></tr>
          </tbody>
        </table>
      </section>}
      {verification && <section className="tool-section">
        <h4>双校验</h4>
        <p><span className="tool-badge" data-badge={verification.badge}>{verification.badge}</span></p>
        <Metrics>
          <Metric label="总模拟次数 N">{num(verification.N)}</Metric>
          <Metric label="有效样本数 n_eff">{num(verification.n_eff)}</Metric>
          <Metric label="Wilson 95% 区间">{range(verification.wilson_95)}</Metric>
          <Metric label="区间全宽（比例）">{num(verification.wilson_width)}</Metric>
        </Metrics>
        {verification.badge === '有效样本不足' && verification.needed_n_eff != null && (
          <p className="tool-note">预计达标需 {num(verification.needed_n_eff)} 次有效样本，共抽样约 {num(verification.needed_N)} 次。区间全宽门限为 {num(verification.width_limit)}。</p>
        )}
        {!!verification.conflict_review?.length && <p className="tool-note">依次核查{verification.conflict_review.join('、')}。</p>}
        {verification.limitation && <p className="tool-note">{verification.limitation}</p>}
      </section>}
    </>)}
  </>
}

type MontyResult = {
  theory: { switch: number; stay: number }
  simulation: { switch: number | null; stay: number | null }
  N: number
  n_eff: number
  curve: { trials: number; n_eff: number; switch: number | null; stay: number | null }[]
}

function MontyLab({ input, onChange }: { input: MontyInput; onChange: (input: MontyInput) => void }) {
  const valid = validInteger(input.n_trials, 1, 5_000_000) && validInteger(input.seed, 0, Number.MAX_SAFE_INTEGER)
  const result = useRemote<MontyResult>(valid ? '/api/labs/monty-hall' : undefined, JSON.stringify(input), 180)
  const data = result.data
  const chart = useMemo(() => data ? {
    ...chartBase(), tooltip: { trigger: 'axis', formatter: probabilityTooltip },
    xAxis: { type: 'value', name: '总试验次数', nameLocation: 'middle', nameGap: 28, axisLabel: { formatter: num } },
    yAxis: probabilityAxis('获胜概率', true),
    series: [line('换门获胜', data.curve.map((point) => [point.trials, point.switch])),
      line('留门获胜', data.curve.map((point) => [point.trials, point.stay]), true)],
  } : null, [data])

  return <>
    <div className="tool-form">
      <label className="tool-wide">主持人规则<select value={input.rule} onChange={(event) => onChange({ ...input, rule: event.target.value as MontyInput['rule'] })}>
        <option value="informed">知道车在哪，必开羊门</option><option value="random_goat">随机开门，仅统计开到羊的局</option>
      </select></label>
      <NumberInput label="试验次数 N" value={input.n_trials} min={1} max={5_000_000} change={(n_trials) => onChange({ ...input, n_trials })} />
      <Slider label="调整试验次数 N" value={input.n_trials} min={1} max={200_000} step={1} format={num} change={(n_trials) => onChange({ ...input, n_trials })} />
      <NumberInput label="随机种子" value={input.seed} min={0} max={Number.MAX_SAFE_INTEGER} change={(seed) => onChange({ ...input, seed })} />
    </div>
    {!valid && <p className="tool-error" role="alert">试验次数需在 1 至 5,000,000 之间，种子需为非负整数。</p>}
    {valid && (!data ? <RemoteState error={result.error} loading="正在模拟三门问题…" /> : <section className="tool-results" aria-label="三门问题结果">
      <Metrics>
        <Metric label="总试验次数 N">{num(data.N)}</Metric>
        <Metric label="开到羊的局数 n_eff">{num(data.n_eff)}</Metric>
      </Metrics>
      <table className="tool-table">
        <thead><tr><th scope="col">策略</th><th scope="col">理论获胜率</th><th scope="col">模拟获胜率</th></tr></thead>
        <tbody>
          <tr><th scope="row">换门</th><td>{percent(data.theory.switch)}</td><td>{percent(data.simulation.switch)}</td></tr>
          <tr><th scope="row">留门</th><td>{percent(data.theory.stay)}</td><td>{percent(data.simulation.stay)}</td></tr>
        </tbody>
      </table>
      {!data.n_eff && <p className="tool-note">本次没有开到羊的局，无法估计条件获胜率。</p>}
      {chart && <Chart option={chart} description="横轴为总试验次数，纵轴为开到羊后换门与留门的模拟获胜概率。" />}
    </section>)}
  </>
}

type Interval = { index: number; lower: number; upper: number; covers: boolean }
type IntervalRun = { label: string; theoretical_coverage: number; observed_coverage: number; intervals: Interval[] }
type CoverageResult = {
  groups: number; true_mean: number; correct: IntervalRun; incorrect: IntervalRun | null
  sample_variance: { mean_n: number; mean_n_minus_1: number; theoretical_n: number; theoretical_n_minus_1: number }
}

function intervals(run: IntervalRun, name: string, color: string, offset: number): CustomSeriesOption {
  return {
    type: 'custom', name, animation: false, itemStyle: { color },
    data: run.intervals.map(({ index, lower, upper, covers }) => [lower, upper, index + offset, Number(covers), index]),
    encode: { x: [0, 1], y: 2 },
    renderItem: (_parameters, api) => {
      const [left, y] = api.coord([api.value(0), api.value(2)])
      const [right] = api.coord([api.value(1), api.value(2)])
      const covers = !!api.value(3)
      return { type: 'line', shape: { x1: left, x2: right, y1: y, y2: y },
        style: { stroke: color, lineWidth: covers ? 1.4 : 2, opacity: covers ? 0.6 : 1, lineDash: covers ? [] : [4, 2] } }
    },
  }
}

function intervalDescription(value: Interval | undefined) {
  return value ? `${range([value.lower, value.upper], num)} · ${value.covers ? '覆盖' : '未覆盖'}` : '—'
}

function CoverageLab({ input, onChange }: { input: CoverageInput; onChange: (input: CoverageInput) => void }) {
  const valid = validInteger(input.n, 2, 300_000) && validInteger(input.seed, 0, Number.MAX_SAFE_INTEGER)
    && input.confidence > 0 && input.confidence < 1 && Number.isFinite(input.mean) && input.sigma > 0 && Number.isFinite(input.sigma)
  const result = useRemote<CoverageResult>(valid ? '/api/labs/ci-coverage' : undefined, JSON.stringify(input), 180)
  const data = result.data
  const chart = useMemo(() => {
    if (!data) return null
    const trial = intervals(data.correct, '正确构造', teal, data.incorrect ? -0.18 : 0)
    trial.markLine = {
      silent: true, symbol: 'none', lineStyle: { color: gray, type: 'dashed' },
      label: { formatter: '总体均值 μ', color: gray }, data: [{ xAxis: data.true_mean }],
    }
    return {
      ...chartBase(),
      tooltip: {
        trigger: 'item',
        formatter: ({ seriesName, value }: { seriesName: string; value: number[] }) => (
          `第 ${num(value[4])} 组 · ${seriesName}<br>${range(value.slice(0, 2), num)} · ${value[3] ? '覆盖' : '未覆盖'}`
        ),
      },
      xAxis: { type: 'value', scale: true, name: '区间端点（原量纲）', nameLocation: 'middle', nameGap: 28, axisLabel: { formatter: num } },
      yAxis: { type: 'value', inverse: true, name: '样本组序号', min: 0, max: data.groups + 1, minInterval: 1 },
      series: [trial, ...(data.incorrect ? [intervals(data.incorrect, '错误构造', orange, 0.18)] : [])],
    }
  }, [data])

  return <>
    <div className="tool-form">
      <NumberInput label="样本量 n" value={input.n} min={2} max={300_000} change={(n) => onChange({ ...input, n })} />
      <NumberInput label="置信水平" value={input.confidence} min={0} max={1} step="any" change={(confidence) => onChange({ ...input, confidence })} />
      <Slider label="调整样本量 n" value={input.n} min={2} max={100} step={1} format={num} change={(n) => onChange({ ...input, n })} />
      <Slider label="调整置信水平" value={input.confidence} min={0.001} max={0.999} step={0.001} change={(confidence) => onChange({ ...input, confidence })} />
      <label>总体方差<select value={String(input.variance_known)} onChange={(event) => onChange({ ...input, variance_known: event.target.value === 'true' })}>
        <option value="false">未知</option><option value="true">已知</option>
      </select></label>
      <label>对照规则<select value={input.counterfactual} onChange={(event) => onChange({ ...input, counterfactual: event.target.value as CoverageInput['counterfactual'] })}>
        <option value="none">关闭对照</option><option value="z">误用 Z 临界值</option>
        <option value="wrong_df">误用自由度 n</option><option value="biased_variance">方差分母误用 n</option>
      </select></label>
      <NumberInput label="模拟总体均值 μ" value={input.mean} step="any" change={(mean) => onChange({ ...input, mean })} />
      <NumberInput label="模拟总体标准差 σ" value={input.sigma} min={0} step="any" change={(sigma) => onChange({ ...input, sigma })} />
      <NumberInput label="随机种子" value={input.seed} min={0} max={Number.MAX_SAFE_INTEGER} change={(seed) => onChange({ ...input, seed })} />
    </div>
    {!valid && <p className="tool-error" role="alert">样本量需在 2 至 300,000 之间，置信水平需在 0 与 1 之间，标准差需大于 0，种子需为非负整数。</p>}
    {valid && (!data ? <RemoteState error={result.error} loading="正在生成置信区间…" /> : <>
      <section className="tool-results" aria-label="置信区间覆盖结果">
        <h4>{num(data.groups)} 组独立样本 · 总体均值 μ = {num(data.true_mean)}</h4>
        <table className="tool-table">
          <thead><tr><th scope="col">构造方法</th><th scope="col">理论覆盖率</th><th scope="col">模拟覆盖率</th></tr></thead>
          <tbody>{[data.correct, ...(data.incorrect ? [data.incorrect] : [])].map((run) => (
            <tr key={run.label}><th scope="row">{run.label}</th><td>{percent(run.theoretical_coverage)}</td><td>{percent(run.observed_coverage)}</td></tr>
          ))}</tbody>
        </table>
        <p className="tool-note">每组使用同一批观测构造区间。实线表示覆盖总体均值，虚线表示未覆盖。</p>
        {chart && <Chart option={chart} tall description="各样本置信区间及总体均值参考线。开启对照时，同一抽样组绘制正确和错误构造的区间。" />}
        <details>
          <summary>查看全部 {num(data.groups)} 组区间</summary>
          <table className="tool-table">
            <thead><tr><th scope="col">组号</th><th scope="col">正确构造</th>{data.incorrect && <th scope="col">错误构造</th>}</tr></thead>
            <tbody>{data.correct.intervals.map((interval, index) => (
              <tr key={interval.index}><th scope="row">{num(interval.index)}</th><td>{intervalDescription(interval)}</td>
                {data.incorrect && <td>{intervalDescription(data.incorrect.intervals[index])}</td>}</tr>
            ))}</tbody>
          </table>
        </details>
      </section>
      <section className="tool-section">
        <h4>样本方差比较（原量纲的平方）</h4>
        <table className="tool-table">
          <thead><tr><th scope="col">方差分母</th><th scope="col">理论均值</th><th scope="col">模拟均值</th></tr></thead>
          <tbody>
            <tr><th scope="row">n − 1</th><td>{num(data.sample_variance.theoretical_n_minus_1)}</td><td>{num(data.sample_variance.mean_n_minus_1)}</td></tr>
            <tr><th scope="row">n</th><td>{num(data.sample_variance.theoretical_n)}</td><td>{num(data.sample_variance.mean_n)}</td></tr>
          </tbody>
        </table>
      </section>
    </>)}
  </>
}

type PowerMetrics = { alpha: number; beta: number; power: number; critical: { lower: number | null; upper: number | null } }
type PowerResult = {
  metrics: PowerMetrics; counterfactual: PowerMetrics | null
  density: { z: number; h0: number; h1: number }[]
  areas: Record<'alpha' | 'beta', { side: string; points: { z: number; density: number }[] }[]>
  curve: { effect: number; power: number; counterfactual_power: number | null }[]
}

function PowerLab({ input, onChange }: { input: PowerInput; onChange: (input: PowerInput) => void }) {
  const remote = useRemote<PowerResult>('/api/labs/power', JSON.stringify(input), 180)
  const data = remote.data
  const comparison = input.alternative === 'two-sided' ? '每尾误用 α' : '单尾误用 α/2'
  const atAlternative = input.alternative === 'less' ? input.effect < 0 : input.alternative === 'greater' ? input.effect > 0 : input.effect !== 0
  const pivot = input.sigma_known ? 'Z' : 'T'
  const shapes = useMemo(() => {
    if (!data) return null
    const shade = (kind: 'alpha' | 'beta', name: string, color: string) => data.areas[kind].map(({ points }) => ({
      ...line(name, points.map(({ z, density }) => [z, density])),
      lineStyle: { opacity: 0 }, itemStyle: { color }, areaStyle: { color, opacity: .34 },
    }))
    const density = {
      ...chartBase(), tooltip: { trigger: 'axis' },
      xAxis: { type: 'value', name: pivot, nameLocation: 'middle', nameGap: 28 }, yAxis: { type: 'value', name: '密度' },
      series: [
        ...shade('alpha', 'α · H₀ 拒绝区', '#cb7327'), ...shade('beta', atAlternative ? 'β · H₁ 未拒绝区' : '指定点未拒绝区', '#627cc2'),
        { ...line('H₀ 密度', data.density.map((point) => [point.z, point.h0])), itemStyle: { color: teal } },
        { ...line(atAlternative ? 'H₁ 密度' : '指定点密度', data.density.map((point) => [point.z, point.h1])), itemStyle: { color: orange } },
      ],
    }
    const curve = {
      ...chartBase(), tooltip: { trigger: 'axis', formatter: probabilityTooltip },
      xAxis: { type: 'value', name: '效应量 δ', nameLocation: 'middle', nameGap: 28 }, yAxis: probabilityAxis('拒绝概率', true),
      series: [line('正确规则', data.curve.map((point) => [point.effect, point.power])),
        ...(data.counterfactual ? [line(comparison, data.curve.map((point) => [point.effect, point.counterfactual_power]), true)] : [])],
    }
    return { density, curve }
  }, [data, comparison, atAlternative, pivot])
  const showCritical = (metrics: PowerMetrics) => [metrics.critical.lower, metrics.critical.upper].filter((entry): entry is number => entry != null).map(num).join(' / ')

  return <>
    <p className="tool-note">正态均值 {pivot} 检验。δ 为指定真实均值与原假设均值之差除以总体标准差。</p>
    <div className="tool-form">
      <Slider label="效应量 δ" value={input.effect} min={-5} max={5} step={.01} format={num} change={(effect) => onChange({ ...input, effect })} />
      <Slider label="样本量 n" value={input.n} min={input.sigma_known ? 1 : 2} max={Math.max(120, input.n)} step={1} format={num} change={(n) => onChange({ ...input, n })} />
      <Slider label="显著性水平 α" value={input.alpha} min={Math.min(.001, input.alpha)} max={Math.max(.25, input.alpha)} step={input.alpha < .001 ? .0001 : .001} change={(alpha) => onChange({ ...input, alpha })} />
      <label>检验方向<select value={input.alternative} onChange={(event) => onChange({ ...input, alternative: event.target.value as PowerInput['alternative'] })}>
        <option value="two-sided">双侧 ≠</option><option value="greater">右侧 &gt;</option><option value="less">左侧 &lt;</option>
      </select></label>
      <label>总体方差<select value={String(input.sigma_known)} onChange={(event) => {
        const sigma_known = event.target.value === 'true'
        onChange({ ...input, sigma_known, n: sigma_known ? input.n : Math.max(input.n, 2) })
      }}><option value="true">已知</option><option value="false">未知</option></select></label>
      <label className="tool-check"><input type="checkbox" checked={input.compare} onChange={(event) => onChange({ ...input, compare: event.target.checked })} />显示尾部误用对照</label>
    </div>
    {!data ? <RemoteState error={remote.error} loading="正在计算拒绝域与功效…" /> : <section className="tool-results" aria-label="假设检验与功效结果">
      <table className="tool-table">
        <thead><tr><th scope="col">规则</th><th scope="col">临界值</th><th scope="col">实际 α</th><th scope="col">{atAlternative ? 'β' : '未拒绝概率'}</th><th scope="col">{atAlternative ? '功效 1−β' : '拒绝概率'}</th></tr></thead>
        <tbody>{[['正确规则', data.metrics], ...(data.counterfactual ? [[comparison, data.counterfactual]] : [])].map(([label, entry]) => {
          const metrics = entry as PowerMetrics
          return <tr key={String(label)}><th scope="row">{String(label)}</th><td>{showCritical(metrics)}</td><td>{percent(metrics.alpha)}</td><td>{percent(metrics.beta)}</td><td>{percent(metrics.power)}</td></tr>
        })}</tbody>
      </table>
      {data.counterfactual && input.alternative === 'two-sided' && <p className="tool-note">双侧各留 α 会扩大拒绝区。两尾互不重叠时，实际第一类错误率为 2α。</p>}
      {!atAlternative && <p className="tool-note">指定点不属于当前备择，表中给出该点的拒绝与未拒绝概率。</p>}
      {shapes && <>
        <Chart option={shapes.density} description={`原假设边界与指定点下的 ${pivot} 密度，以及两种事件的面积。`} />
        <Chart option={shapes.curve} description="拒绝概率随效应量变化。虚线表示用错尾部概率时的结果。" />
      </>}
    </section>}
  </>
}

function DistributionLab({ input, onChange }: { input: DistributionInput; onChange: (input: DistributionInput) => void }) {
  const request = { ...input, n_trials: Math.min(input.n_trials, 200000) }
  const remote = useRemote<{ event: string; analytic_probability: number; estimate: number; badge: string; wilson_95: number[] }>('/api/labs/distribution', JSON.stringify(request), 180)
  const data = remote.data
  return <>
    <div className="tool-form">
      <Slider label="门限 x" value={input.threshold} min={0} max={Math.max(5, input.threshold)} step={.05} format={num} change={(threshold) => onChange({ ...input, threshold })} />
      {input.case === 'exponential_extrema' && <label>极值类型<select value={input.statistic} onChange={(event) => onChange({ ...input, statistic: event.target.value as DistributionInput['statistic'] })}>
        <option value="min">最小值</option><option value="max">最大值</option>
      </select></label>}
    </div>
    {!data ? <RemoteState error={remote.error} loading="正在重跑抽样…" /> : <section className="tool-results" aria-label="函数分布模拟结果">
      <h4>{data.event}</h4>
      <Metrics><Metric label="理论概率">{percent(data.analytic_probability)}</Metric><Metric label="模拟频率">{percent(data.estimate)}</Metric><Metric label="Wilson 95% 区间">{range(data.wilson_95)}</Metric></Metrics>
      <p><span className="tool-badge" data-badge={data.badge}>{data.badge}</span></p>
    </section>}
  </>
}

type MasteryItem = { knowledge_id: string; alpha: number; beta: number; mean: number; ci95: number[]; count: number }
type Density = { knowledge_id: string; points: [number, number][] }
type Calibration = { brier_score: number | null; count: number; bins: { confidence: number; count: number; actual: number | null }[]; high_confidence_wrong_count: number }
type Review = { knowledge_id: string; due_at: string; interval_days: number; recent_same_miss_count: number; high_confidence_wrong: boolean; wrong_causes: string[] }
type TextbookItem = { title: string; verified: boolean }

const causeNames: Record<string, string> = {
  conditional_direction: '条件概率方向', event_independence: '事件独立性',
  expectation_factorization: '期望的乘积法则', variance_additivity: '方差的可加条件',
  algebra_mismatch: '代数变形不等价', unknown_variance_z: '方差未知时误用 Z 临界值',
  sample_variance_n: '样本方差分母误用 n', wrong_degrees_of_freedom: '自由度错误',
  sampling_binomial: '无放回抽样误用二项分布', inverse_jacobian: '逆变换漏乘绝对导数', transform_branches: '变换漏合并分支',
  extrema_event: '最大值与最小值事件混淆', test_critical_tail: '单双侧尾概率分配错误',
  test_error_type: '两类错误定义混淆', p_value_definition: 'p 值定义混淆',
}

function KnowledgeName({ id }: { id: string }) {
  const { data } = useRemote<TextbookItem>(`/api/textbook/items/${encodeURIComponent(id)}`)
  return <MathText text={data?.verified === true ? data.title : id} />
}

function MasteryDensity({ item, revision }: { item: MasteryItem; revision: number }) {
  const { data, error } = useRemote<Density>(`/api/mastery/${encodeURIComponent(item.knowledge_id)}/density`, undefined, 0, revision)
  const option = useMemo(() => data ? {
    ...chartBase(), legend: { show: false }, tooltip: { trigger: 'axis' },
    xAxis: probabilityAxis('掌握概率'), yAxis: { type: 'value', name: '概率密度' },
    series: [line('掌握度估计曲线', data.points)],
  } : null, [data])
  if (!option) return <RemoteState error={error} loading="正在读取掌握度估计曲线…" />
  return <Chart option={option} description={`掌握度估计曲线，横轴为掌握概率。Beta(${item.alpha}, ${item.beta})。`} />
}

function CalibrationPlot({ data }: { data: Calibration }) {
  const option = useMemo(() => ({
    ...chartBase(), tooltip: { trigger: 'axis', formatter: probabilityTooltip },
    xAxis: probabilityAxis('自报把握程度'), yAxis: probabilityAxis('实际正确率', true),
    series: [line('理想校准', [[0, 0], [1, 1]], true),
      { type: 'scatter', name: '实际正确率', symbolSize: 8, data: data.bins.filter((bin) => bin.actual != null).map((bin) => [bin.confidence, bin.actual]) }],
  }), [data])
  return <>
    <Metrics>
      <Metric label="Brier 分数">{num(data.brier_score)}</Metric>
      <Metric label="独立作答次数">{num(data.count)}</Metric>
      <Metric label="高把握但答错">{num(data.high_confidence_wrong_count)} 次</Metric>
    </Metrics>
    <Chart option={option} description="把握程度校准。横轴为自报把握程度，纵轴为实际正确率，虚线为理想校准。" />
    <table className="tool-table">
      <thead><tr><th scope="col">把握程度</th><th scope="col">作答次数</th><th scope="col">实际正确率</th></tr></thead>
      <tbody>{data.bins.map((bin) => <tr key={bin.confidence}><th scope="row">{percent(bin.confidence)}</th><td>{num(bin.count)}</td><td>{percent(bin.actual)}</td></tr>)}</tbody>
    </table>
  </>
}

export function MasteryPanel({ revision }: { revision: number }) {
  const mastery = useRemote<{ items: MasteryItem[] }>('/api/mastery', undefined, 0, revision)
  const calibration = useRemote<Calibration>('/api/calibration', undefined, 0, revision)
  const queue = useRemote<{ items: Review[] }>('/api/review-queue', undefined, 0, revision)
  const [selected, setSelected] = useState<string>()
  const selectedItem = mastery.data?.items.find((item) => item.knowledge_id === selected)

  return <div className="tool-panel">
    <section className="tool-section">
      <h3>掌握度估计</h3>
      <p className="tool-note">每次可判分的无提示作答会更新掌握度估计。<small className="tech-note">Beta 后验</small></p>
      {!mastery.data ? <RemoteState error={mastery.error} loading="正在读取掌握度…" /> : mastery.data.items.length === 0 ? <p className="tool-note">完成一次可判分的无提示复测后，这里会显示掌握度。</p> : <>
        <div className="tool-mastery-list">
          {mastery.data.items.map((item) => <button key={item.knowledge_id} type="button" className="tool-mastery-item" aria-expanded={item.knowledge_id === selected}
            onClick={() => setSelected((previous) => previous === item.knowledge_id ? undefined : item.knowledge_id)}>
            <strong><KnowledgeName id={item.knowledge_id} /></strong>
            <span className="tool-mastery-value">{percent(item.mean)}</span>
            <small>95% 区间 {range(item.ci95)} · 作答 {num(item.count)} 次 · Beta({num(item.alpha)}, {num(item.beta)})</small>
          </button>)}
        </div>
        {selectedItem && <MasteryDensity item={selectedItem} revision={revision} />}
      </>}
    </section>
    <section className="tool-section">
      <h3>把握程度校准</h3>
      {!calibration.data ? <RemoteState error={calibration.error} loading="正在读取校准结果…" /> : calibration.data.count === 0 ? <p className="tool-note">提交带把握程度的独立作答后，这里会显示校准结果。</p> : <CalibrationPlot data={calibration.data} />}
    </section>
    <section className="tool-section">
      <h3>复习队列</h3>
      {!queue.data ? <RemoteState error={queue.error} loading="正在读取复习队列…" /> : queue.data.items.length === 0 ? <p className="tool-note">当前没有已排定的复习任务。</p> : <ol className="tool-review-list">
        {queue.data.items.map((item) => <li key={item.knowledge_id}>
          <strong><KnowledgeName id={item.knowledge_id} /></strong>
          <p className="tool-note">到期 <time dateTime={item.due_at}>{date.format(new Date(item.due_at))}</time> · 间隔 {num(item.interval_days)} 天</p>
          {!!item.recent_same_miss_count && <p className="tool-note">近期同类错因出现 {num(item.recent_same_miss_count)} 次</p>}
          {item.high_confidence_wrong && <span className="tool-badge" data-badge="高把握但答错">高把握但答错</span>}
          {!!item.wrong_causes.length && <p className="tool-note">错因 {item.wrong_causes.map((cause) => causeNames[cause] ?? cause).join('、')}</p>}
        </li>)}
      </ol>}
    </section>
  </div>
}
