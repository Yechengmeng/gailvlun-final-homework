import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { MathText } from './MathText'
import { Segmented, useTheme } from './workbench-ui'
import './tools-panel.css'
import './flipper-panel.css'

type Group = 'sampling' | 'alarm' | 'interval' | 'test'
type Params = Record<string, number | boolean | string>
export type FlipperPreset = { group: Group; params?: Params; requestId: number; experiment?: boolean }
type Launch = { lab: string; params: Params }
type Props = {
  preset?: FlipperPreset
  onSource: (page: number, title?: string) => void
  onLab: (launch: Launch) => void
  onRetest: (caseId: string, parameters?: Params) => void
}
type Source = { id: string; title: string; printed_page: number; pdf_page: number; verified: boolean }
type Metric = {
  key: string; label: string; value: number | string | [number | null, number | null] | null
  format: 'number' | 'probability' | 'cutoff' | 'interval'; exact?: string
}
type Variant = {
  condition: string; model: string; formulas: string[]; metrics: Metric[]
  explanation: string; sources: Source[]; lab: Launch | null; lab_note: string | null
}
type Chart = {
  title: string; x_label: string; y_label: string; logarithmic: boolean
  series: { label: string; points: [number, number][] }[]
}
type Comparison = {
  group: Group; params: Params; active_index: 0 | 1; stem: [string, string]
  variants: [Variant, Variant]; charts: Chart[]; takeaway: string; retest: string
}
type Request = { group: Group; params: Params }
type Load = { request: Request; result?: Comparison; error?: string }
type NumberField = [key: string, label: string, min: number, max: number, step: number | 'any']

const LazyChart = lazy(() => import('./ToolChart'))
const groups: Record<Group, { label: string; fields: NumberField[] }> = {
  sampling: { label: '有放回 ⇄ 无放回', fields: [
    ['population', '总体数 N', 1, 100_000, 1], ['successes', '目标件数 K', 0, 100_000, 1],
    ['draws', '抽取数 n', 1, 100, 1], ['observed', '命中数 k', 0, 100, 1],
  ] },
  alarm: { label: '独立复测 ⇄ 复用报警', fields: [
    ['prior', '缺陷概率', 0, 1, 'any'], ['sensitivity', '有缺陷时报警率', 0, 1, 'any'],
    ['false_positive_rate', '无缺陷时误报率', 0, 1, 'any'],
  ] },
  interval: { label: '方差已知 ⇄ 未知', fields: [
    ['n', '样本量 n', 2, 5000, 1], ['confidence', '置信水平', 0.0001, 0.9999, 'any'],
    ['mean', '样本均值', -1e9, 1e9, 'any'], ['sigma', '总体标准差 σ', 1e-9, 1e9, 'any'],
    ['sample_sd', '样本标准差 s', 1e-9, 1e9, 'any'],
  ] },
  test: { label: '单侧 ⇄ 双侧检验', fields: [
    ['n', '样本量 n', 1, 5000, 1], ['alpha', '显著性水平 α', 0.0001, 0.5, 'any'],
    ['null_mean', '原假设均值', -1e9, 1e9, 'any'], ['observed_mean', '样本均值', -1e9, 1e9, 'any'],
    ['alternative_mean', '计算功效的真实均值', -1e9, 1e9, 'any'], ['sigma', '总体标准差 σ', 1e-9, 1e9, 'any'],
  ] },
}

const groupTabs = (Object.keys(groups) as Group[]).map((id) => ({ id, title: groups[id].label }))
const sliderScales: Record<string, [min: number, max: number, step: number]> = {
  population: [1, 100, 1], successes: [0, 100, 1], draws: [1, 100, 1], observed: [0, 100, 1],
  prior: [0, 1, 0.001], sensitivity: [0, 1, 0.001], false_positive_rate: [0, 1, 0.001],
  n: [1, 100, 1], confidence: [0.5, 0.999, 0.001], alpha: [0.001, 0.25, 0.001],
  mean: [-20, 20, 0.1], null_mean: [-20, 20, 0.1], observed_mean: [-20, 20, 0.1],
  alternative_mean: [-20, 20, 0.1], sigma: [0.1, 20, 0.1], sample_sd: [0.1, 20, 0.1],
}

const flags: Record<Group, string> = { sampling: 'replace', alarm: 'independent', interval: 'variance_known', test: 'two_sided' }
const labs: Record<string, string> = {
  sampling: '查看抽样实验', bayes: '打开贝叶斯实验', 'ci-coverage': '打开区间覆盖实验', power: '打开功效实验',
}
const numbers = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 6 })
const probabilities = new Intl.NumberFormat('zh-CN', { style: 'percent', maximumFractionDigits: 4 })

async function fetchComparison(request: Request, signal: AbortSignal): Promise<Comparison> {
  const response = await fetch('/api/tools/flipper', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request), signal,
  })
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = payload?.detail
    throw new Error(typeof detail === 'string' ? detail : `计算请求失败（${response.status}）。`)
  }
  return payload as Comparison
}

function formatNumber(value: number): string {
  return value !== 0 && Math.abs(value) < 1e-6 ? value.toExponential(3) : numbers.format(value)
}

function formatProbability(value: number): string {
  return value > 0 && value < 1e-6 ? `${(value * 100).toExponential(3)}%` : probabilities.format(value)
}

function valueText(metric: Metric): string {
  const { value, format } = metric
  if (value === null) return '未定义'
  if (Array.isArray(value)) {
    const [lower, upper] = value
    if (format === 'interval' && lower !== null && upper !== null) {
      return `[${formatNumber(lower)}, ${formatNumber(upper)}]`
    }
    return [lower === null ? '' : `Z < ${formatNumber(lower)}`, upper === null ? '' : `Z > ${formatNumber(upper)}`]
      .filter(Boolean).join(' 或 ')
  }
  if (typeof value === 'string') return value
  return format === 'probability' ? formatProbability(value) : formatNumber(value)
}

function ComparisonChart({ chart }: { chart: Chart }) {
  const dark = useTheme() === 'dark'
  const axisColor = dark ? '#a1a1aa' : '#5c5b56'
  const lineColor = dark ? '#34343b' : '#e1e0da'
  const xAxis = chart.logarithmic ? {
    type: 'log', logBase: 2, min: chart.series[0].points[0][0], max: chart.series[0].points.at(-1)?.[0],
  } : { type: 'value', minInterval: 1, max: chart.series[0].points.at(-1)?.[0] }
  const option = {
    color: dark ? ['#70a7fb', '#45c9ac'] : ['#2563a4', '#127b67'],
    tooltip: { trigger: 'axis', valueFormatter: formatProbability, backgroundColor: dark ? '#222228' : '#ffffff', borderColor: lineColor, textStyle: { color: dark ? '#fefefe' : '#17181a' } },
    grid: { left: 8, right: 20, top: 17, bottom: 48, outerBoundsMode: 'same' },
    legend: { bottom: 0, itemWidth: 19, textStyle: { color: axisColor } },
    xAxis: { ...xAxis, name: chart.x_label, nameLocation: 'middle', nameGap: 25, nameTextStyle: { color: axisColor }, axisLabel: { color: axisColor }, axisLine: { lineStyle: { color: axisColor } } },
    yAxis: { type: 'value', min: 0, axisLabel: { color: axisColor, formatter: (value: number) => formatProbability(value) }, splitLine: { lineStyle: { color: lineColor } } },
    series: chart.series.map((series, index) => ({
      name: series.label, type: 'line', data: series.points, symbolSize: 5,
      symbol: index === 0 ? 'circle' : 'diamond', showSymbol: series.points.length <= 26,
      lineStyle: { width: 2, type: index === 0 ? 'solid' : 'dashed' },
    })),
  }
  return <section className="flipper-chart">
    <h4>{chart.title}</h4>
    <Suspense fallback={<p className="tool-note">正在加载曲线…</p>}>
      <LazyChart option={option} description={`${chart.title}，横轴为${chart.x_label}，纵轴为${chart.y_label}。`} />
    </Suspense>
  </section>
}

function VariantCard({ variant, active, onSource }: { variant: Variant; active: boolean; onSource: Props['onSource'] }) {
  return <article className="flipper-variant" data-active={active}>
    <header>
      <p>{variant.condition}</p>
      <h4>{variant.model}</h4>
    </header>
    <p><MathText text={variant.explanation} /></p>
    <div className="flipper-formulas">
      {variant.formulas.map((formula) => <div key={formula} className="flipper-formula"><MathText text={`$$${formula}$$`} /></div>)}
    </div>
    <dl className="flipper-metrics">
      {variant.metrics.map((metric) => <div key={metric.key}>
        <dt>{metric.label}</dt>
        <dd>{valueText(metric)}{metric.exact?.includes('/') && <small>（{metric.exact}）</small>}</dd>
      </div>)}
    </dl>
    {variant.sources.some((source) => source.verified) && <div className="flipper-sources">
      {variant.sources.filter((source) => source.verified).map((source) => <button
        className="secondary" type="button" key={source.id} onClick={() => onSource(source.pdf_page, source.title)}
      >{source.title} · 印刷 P.{source.printed_page}</button>)}
    </div>}
  </article>
}

function FlipperParameters({ group, params, pending, onSubmit }: {
  group: Group; params: Params; pending: boolean; onSubmit: (event: FormEvent<HTMLFormElement>) => void
}) {
  const fields = groups[group].fields
  const [values, setValues] = useState<Record<string, string>>(() => (
    Object.fromEntries(fields.map(([name]) => [name, String(params[name])]))
  ))
  const debounce = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => clearTimeout(debounce.current), [])

  function setValue(name: string, value: string, form?: HTMLFormElement | null) {
    clearTimeout(debounce.current)
    setValues((current) => ({ ...current, [name]: value }))
    if (form) debounce.current = setTimeout(() => {
      if (form.checkValidity()) form.requestSubmit()
    }, 220)
  }

  const numberFor = (key: string) => Number(values[key] || params[key])

  return <form className="tool-form flipper-inputs" onSubmit={(event) => {
    clearTimeout(debounce.current)
    onSubmit(event)
  }} aria-label="调整题目参数">
    <h4>调节参数</h4>
    {fields.map(([name, label, min, max, step]) => {
      const [scaleMin, scaleMax, scaleStep] = sliderScales[name]
      const value = numberFor(name)
      const population = numberFor('population')
      const draws = numberFor('draws')
      const lower = name === 'population' ? Math.max(numberFor('successes'), draws, min)
        : name === 'draws' ? Math.max(numberFor('observed'), min) : min
      const upper = name === 'successes' || name === 'draws' ? Math.min(population, max)
        : name === 'observed' ? Math.min(draws, max) : max
      const sliderMin = Math.max(lower, Math.min(scaleMin, value))
      const sliderMax = Math.min(upper, Math.max(scaleMax, value))
      return <div className="flipper-field" key={name}>
        <label>
          <span>{label}</span>
          <input type="number" name={name} min={min} max={max} step={step} value={values[name]} required
            onChange={(event) => setValue(name, event.currentTarget.value)} />
        </label>
        <input type="range" aria-label={`${label}滑杆`} min={sliderMin}
          max={Math.max(sliderMin, sliderMax)} step={scaleStep} value={value}
          onChange={(event) => setValue(name, event.currentTarget.value, event.currentTarget.form)} />
      </div>
    })}
    {group === 'test' && <label>单侧方向<select name="side" defaultValue={String(params.side)}>
      <option value="right">右侧（均值偏大）</option><option value="left">左侧（均值偏小）</option>
    </select></label>}
    <button className="secondary" type="submit" disabled={pending}>更新参数</button>
  </form>
}

export function FlipperPanel(props: Props) {
  return <FlipperWorkspace key={props.preset?.requestId ?? 'default'} {...props} />
}

function FlipperWorkspace({ preset, onSource, onLab, onRetest }: Props) {
  const [request, setRequest] = useState<Request>(() => ({ group: preset?.group ?? 'sampling', params: preset?.params ?? {} }))
  const [loaded, setLoaded] = useState<Load>()
  const [visible, setVisible] = useState<Comparison>()
  const [selected, setSelected] = useState<0 | 1>()
  const [experimentView, setExperimentView] = useState(preset?.experiment === true)
  const pending = loaded?.request !== request
  const result = visible?.group === request.group ? visible : undefined
  const active = selected ?? result?.active_index ?? 0
  const group = request.group
  const experiment = group === 'sampling' && experimentView

  useEffect(() => {
    const abort = new AbortController()
    fetchComparison(request, abort.signal).then((result) => {
      if (abort.signal.aborted) return
      setVisible(result)
      setLoaded({ request })
    }).catch((error: Error) => {
      if (abort.signal.aborted) return
      setLoaded({ request, error: error.name === 'TypeError' ? '无法连接本地计算服务。' : error.message })
    })
    return () => abort.abort()
  }, [request])

  function switchGroup(next: Group) {
    if (next === group) return
    setSelected(undefined)
    setRequest({ group: next, params: {} })
  }

  function calculate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!result) return
    const inputs = new FormData(event.currentTarget)
    const params = { ...result.params }
    for (const [field] of groups[group].fields) params[field] = Number(inputs.get(field))
    if (group === 'test') params.side = String(inputs.get('side'))
    params[flags[group]] = group === 'test' ? active === 1 : active === 0
    setRequest({ group, params })
  }

  const error = loaded?.request === request ? loaded.error : undefined
  const activeVariant = result?.variants[active]
  const launch = activeVariant?.lab
  const charts = result?.charts.map((chart) => <ComparisonChart key={chart.title} chart={chart} />)

  return <section className="tool-panel flipper-panel" aria-label={experiment ? '抽样实验' : '题干改字仪'}>
    <header className="flipper-header">
      <h3>{experiment ? '有放回与无放回抽样实验' : '题干改字仪'}</h3>
      <p className="tool-note">{experiment ? '调整总体和抽样参数，比较命中次数分布与大总体极限。' : '点题干里的蓝色条件，查看同一组数据怎样改变模型、公式和结果。'}</p>
      {experiment && <button className="secondary flipper-back" type="button" onClick={() => setExperimentView(false)}>返回题干改字仪</button>}
    </header>
    {!experiment && <Segmented items={groupTabs} value={group} onChange={switchGroup} label="条件对照主题" prefix="flipper-group" />}
    <div className="flipper-content" {...(!experiment && { role: 'tabpanel', id: 'flipper-group-panel', 'aria-labelledby': `flipper-group-${group}` })}>
    {pending && <p className="tool-note" role="status">{result ? '正在更新，暂显示上次结果…' : '正在计算条件对照…'}</p>}
    {error && <div className="flipper-error">
      <p className="tool-error" role="alert">{error}{result ? '下方保留上次结果。' : ''}</p>
      {!result && <button className="secondary" type="button" onClick={() => setRequest({ group, params: {} })}>用默认参数重试</button>}
    </div>}
    {result && <>
      <p className="flipper-stem">
        <MathText text={result.stem[0]} /> <button
          type="button" className="flipper-keyword" onClick={() => setSelected(active === 0 ? 1 : 0)}
          aria-label={`切换题干条件，当前为${result.variants[active].condition}`} title={`切换到${result.variants[1 - active].condition}`}
        >{result.variants[active].condition}</button><MathText text={result.stem[1]} />
      </p>
      <div className="flipper-layout">
        <div className="flipper-stage">
          {experiment && charts}
          <div className="flipper-pair" aria-label="两种条件的结果对照" aria-busy={pending}>
            {result.variants.map((variant, index) => <VariantCard
              key={variant.condition} variant={variant} active={index === active} onSource={onSource}
            />)}
          </div>
          <p className="flipper-takeaway">{result.takeaway}</p>
          <div className="flipper-actions">
            {launch && !experiment && <button type="button" className="secondary" onClick={() => onLab(launch)}>{labs[launch.lab] ?? '打开关联实验'}</button>}
            <button type="button" className="secondary" onClick={() => {
              if (group === 'sampling') onRetest(result.retest, { replace: active === 0 })
              else if (group === 'alarm') onRetest(active === 0 ? 'bayes_2_3_2' : 'reused_alarm')
              else if (group === 'interval') onRetest(active === 0 ? 'ci_7_2_1' : 'ci_7_2_2')
              else onRetest(result.retest, { alternative: active === 1 ? 'two-sided' : result.params.side === 'left' ? 'less' : 'greater' })
            }}>做一道无提示复测</button>
          </div>
          {activeVariant?.lab_note && <p className="tool-note">{activeVariant.lab_note}</p>}
          {!experiment && charts}
        </div>
        <FlipperParameters key={group} group={group} params={result.params} pending={pending} onSubmit={calculate} />
      </div>
    </>}
    </div>
  </section>
}
