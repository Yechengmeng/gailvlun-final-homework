import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import type { ChangeEvent, FormEvent } from 'react'
import type { CustomSeriesOption } from 'echarts/charts'
import type { EChartsCoreOption } from 'echarts/core'
import { MathText } from './MathText'
import { Segmented } from './workbench-ui'
import { studentText } from './studentText'
import './tools-panel.css'
import './compass-panel.css'

const LazyChart = lazy(() => import('./ToolChart'))

type Premise = 'yes' | 'no' | 'unknown'
type Conditions = {
  goal: 'estimate' | 'test'
  parameter: 'mean' | 'variance'
  design: 'one' | 'independent' | 'paired' | 'unknown'
  normality: Premise
  sigma_known: Premise
  equal_variance: Premise
  alternative: 'two-sided' | 'less' | 'greater'
  alpha: number
}
type Step = { title: string; text: string }
type Reference = { id: string; title: string; number?: string; printed_page: number; pdf_page: number; verified: boolean; relation: 'direct' | 'foundation' }
type Decision = {
  status: 'ready' | 'missing' | 'unsupported'
  method: { id: string; name: string; distribution: string; formula: string; context: string } | null
  reason: string
  assumptions: string[]
  path: { label: string; value: string }[]
  references: Reference[]
  steps: Step[]
}
type Sample = {
  label: string; n: number; mean: number; variance: number | null; median: number
  histogram: { left: number; right: number; count: number }[]
}
type TestReading = { name: string; statistic: number | null; p_value: number | null; interpretation: string }
type Curve = { x: number[]; y: number[] }
type CsvResult = {
  compass: Decision
  summaries: Sample[]
  diagnostics: (TestReading & { label: string })[]
  inference: {
    estimate: number; statistic: number | null; df: number | number[] | null; p_value: number | null
    confidence_interval: [number | null, number | null]; reject: boolean | null; conclusion: string; steps: Step[]
  } | null
  density: (Curve & {
    label: string; critical: number[]; statistic: number | null; alternative: Conditions['alternative']
    critical_tails: Curve[]; p_value_tails: Curve[]
  }) | null
  warnings: string[]
  alternatives: (TestReading & { hypothesis: string })[]
}

const compassDefaults: Conditions = {
  goal: 'test', parameter: 'mean', design: 'one', normality: 'yes', sigma_known: 'no',
  equal_variance: 'unknown', alternative: 'two-sided', alpha: 0.05,
}
const csvDefaults: Conditions = { ...compassDefaults, design: 'unknown', normality: 'unknown', sigma_known: 'unknown' }
const maxCsvBytes = 1_000_000
const decimal = new Intl.NumberFormat('zh-CN', { maximumSignificantDigits: 6 })
const premises = [['unknown', '未确定'], ['yes', '是'], ['no', '否']] as const
const examples = [
  {
    key: 'equal', title: '近似正态 · 等方差', context: '两台校准设备分别测量独立试件。已依据设备设计假定两组总体方差相同。',
    headers: ['设备 A', '设备 B'], normality: 'yes', equal_variance: 'yes',
    first: [49, 54, 50.2, 47, 52.5, 56, 48, 52, 51, 49.5, 45, 50],
    second: [52.5, 46, 54, 53, 49, 52, 56, 49.5, 58, 50, 53.5, 51.5],
  },
  {
    key: 'unequal', title: '近似正态 · 方差不同', context: '对照两种独立生产工艺的测量结果。两条工艺的稳定性不同，允许总体方差不同。',
    headers: ['工艺 A', '工艺 B'], normality: 'yes', equal_variance: 'no',
    first: [50.2, 48, 52, 49.8, 51.2, 48.6, 49, 50.8, 49.1, 51, 50, 51.5],
    second: [65, 44, 48, 58, 31, 46, 62, 53, 76, 55, 52, 40],
  },
  {
    key: 'skewed', title: '小样本 · 明显右偏', context: '比较两处实验室各自的独立排队记录（秒）。少数等待时间很长。',
    headers: ['实验室 A', '实验室 B'], normality: 'no', equal_variance: 'unknown',
    first: [14, 49, 13, 15, 96, 16, 14, 17],
    second: [14, 11, 50, 12, 13, 16, 15, 12],
  },
] as const

function number(value: number | null) {
  if (value === null) return '—'
  if (value !== 0 && (Math.abs(value) < 0.0001 || Math.abs(value) >= 1e6)) return value.toExponential(3)
  return decimal.format(value)
}

async function request<T>(url: string, body: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body, signal })
  const data = await response.json()
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '输入格式有误，请检查后重试。')
  return data
}

function errorMessage(error: unknown) {
  return error instanceof Error && !(error instanceof SyntaxError || error instanceof TypeError)
    ? error.message : '暂时无法读取结果，请检查服务后重试。'
}

function Choice<T extends string>({ label, value, options, change }: {
  label: string; value: T; options: ReadonlyArray<readonly [T, string]>; change: (value: T) => void
}) {
  return <label>{label}<select value={value} onChange={(event) => change(event.target.value as T)}>
    {options.map(([key, text]) => <option key={key} value={key}>{text}</option>)}
  </select></label>
}

function ConditionFields({ value, change, csv = false }: { value: Conditions; change: (value: Conditions) => void; csv?: boolean }) {
  const alphaLabel = value.goal === 'test' ? '显著性水平 α' : '总尾部概率 α'
  return <div className="tool-form">
    <Choice label="任务" value={value.goal} options={[["test", "假设检验"], ["estimate", "区间估计"]]} change={(goal) => change({ ...value, goal })} />
    <Choice label="待推断参数" value={value.parameter} options={[
      ['mean', value.design === 'independent' || value.design === 'paired' ? '均值差' : '均值'],
      ['variance', value.design === 'independent' ? '方差比' : '方差'],
    ]} change={(parameter) => change({ ...value, parameter })} />
    <Choice label="样本设计" value={value.design} options={[
      ['unknown', '未确定'], ['one', '单样本'], ['independent', '两独立样本'], ['paired', '成对样本'],
    ]} change={(design) => change({ ...value, design })} />
    <Choice label={value.design === 'paired' ? '配对差值可假定正态' : '总体可假定正态'} value={value.normality}
      options={premises} change={(normality) => change({ ...value, normality })} />
    {value.parameter === 'mean' && <Choice label={value.design === 'paired' ? '差值总体方差已知' : '总体方差已知'} value={value.sigma_known}
      options={premises} change={(sigma_known) => change({ ...value, sigma_known })} />}
    {value.parameter === 'mean' && value.design === 'independent' && value.sigma_known !== 'yes' &&
      <Choice label="两总体可假定等方差" value={value.equal_variance} options={premises}
        change={(equal_variance) => change({ ...value, equal_variance })} />}
    <Choice label={value.goal === 'test' ? '备择方向' : '区间类型'} value={value.alternative} options={value.goal === 'test' ? [
      ['two-sided', '双侧（≠）'], ['less', '左侧（<）'], ['greater', '右侧（>）'],
    ] : [['two-sided', '双侧区间'], ['less', '单侧上限'], ['greater', '单侧下限']]}
      change={(alternative) => change({ ...value, alternative })} />
    {csv ? <label>{alphaLabel}<input type="number" min="0" max="1" step="any" required
      value={Number.isNaN(value.alpha) ? '' : value.alpha} onChange={(event) => change({ ...value, alpha: event.target.valueAsNumber })} /></label>
      : <Choice label={alphaLabel} value={String(value.alpha)} options={[["0.1", "0.10"], ["0.05", "0.05"], ["0.01", "0.01"]]}
        change={(alpha) => change({ ...value, alpha: Number(alpha) })} />}
  </div>
}

function Steps({ steps }: { steps: Step[] }) {
  return <ol className="compass-steps">{steps.map((step) => <li key={step.title}>
    <strong><MathText text={step.title} /></strong><p><MathText text={step.text} /></p>
  </li>)}</ol>
}

function MethodResult({ data, onSource, showTemplate = true }: { data: Decision; onSource: (page: number) => void; showTemplate?: boolean }) {
  const references = data.references.filter((item) => item.verified === true)
  const placeholder = data.status === 'missing' ? '待补前提' : '当前条件不适用'
  const unequal = data.method?.id === 'welch_t'
  const name = data.method?.name.replace('独立双样本 Welch t', '方差不等时的双样本 t ') ?? placeholder
  return <section className="tool-section" aria-label="统计方法建议">
    {data.path.length > 0 && <ol className="compass-path" aria-label="当前决策路径">{data.path.map(({ label, value }, index) => (
      <li key={`${label}-${index}`}><span>{studentText(label)}</span><strong><MathText text={value} /></strong></li>
    ))}<li className="compass-path-end" data-status={data.status} aria-current="step">
      <span>方法</span><strong>{name}</strong>
    </li></ol>}
    <div className="tool-results compass-method" data-status={data.status}>
      <h4 aria-live="polite">{name}</h4>
      {unequal && <small className="tech-note">Welch t</small>}
      {data.method?.distribution && <p className="tool-note">参考分布 · <MathText text={data.method.distribution} /></p>}
      {data.reason && <p><MathText text={data.reason} /></p>}
      {data.method?.formula && <div className="compass-formula"><MathText text={`$$${data.method.formula}$$`} /></div>}
      {data.method?.context && <p className="tool-note"><MathText text={data.method.context} /></p>}
      {data.assumptions.length > 0 && <div><h4>适用前提</h4><ul className="compass-bullets">
        {data.assumptions.map((assumption) => <li key={assumption}><MathText text={assumption} /></li>)}
      </ul></div>}
      {references.length > 0 && <div className="compass-references">{references.map((item) => <button type="button" key={item.id}
        className="secondary" onClick={() => onSource(item.pdf_page)}>
        {item.relation === 'direct' ? '原书' : '原书基础'} P.{item.printed_page} · {item.title}
      </button>)}</div>}
    </div>
    {showTemplate && data.steps.length > 0 && <div className="tool-results"><h4>规范作答模板</h4><Steps steps={data.steps} /></div>}
  </section>
}

function CompassDecision({ onSource }: { onSource: (page: number) => void }) {
  const [value, setValue] = useState(compassDefaults)
  const [response, setResponse] = useState<{ body: string; data?: Decision; error?: string }>()
  const body = JSON.stringify(value)
  useEffect(() => {
    const controller = new AbortController()
    request<Decision>('/api/tools/compass', body, controller.signal).then((data) => {
      if (!controller.signal.aborted) setResponse({ body, data })
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setResponse({ body, error: errorMessage(error) })
    })
    return () => controller.abort()
  }, [body])
  const current = response?.body === body ? response : undefined
  return <div className="compass-view">
    <section className="tool-section" aria-label="题目条件">
      <h4>题目条件</h4>
      <ConditionFields value={value} change={setValue} />
    </section>
    {!current ? <p className="tool-note" role="status">正在查找适用方法…</p>
      : current.data ? <MethodResult data={current.data} onSource={onSource} />
        : <p className="tool-error" role="alert">{current.error}</p>}
  </div>
}

const teal = '#23a79a'
const blue = '#5487dc'
const orange = '#d4773b'

function Plot({ option, description }: { option: EChartsCoreOption; description: string }) {
  return <Suspense fallback={<p className="tool-note" role="status">正在加载图表…</p>}>
    <LazyChart option={option} description={description} />
  </Suspense>
}

const histogramBar: CustomSeriesOption['renderItem'] = (_params, api) => {
  const [left, bottom] = api.coord([api.value(0), 0])
  const [right, top] = api.coord([api.value(1), api.value(2)])
  return { type: 'rect', shape: { x: left, y: top, width: right - left, height: bottom - top }, style: { fill: teal, stroke: '#fff', lineWidth: 1 } }
}

function Histogram({ sample }: { sample: Sample }) {
  const bins = sample.histogram
  const single = bins.length === 1 && bins[0].left === bins[0].right ? bins[0] : undefined
  const option = {
    animation: false,
    grid: { left: 42, top: 26, right: 14, bottom: 36 },
    xAxis: { type: 'value', min: bins[0]?.left, max: bins.at(-1)?.right, name: '观测值', nameLocation: 'middle', nameGap: 22, axisLabel: { hideOverlap: true } },
    yAxis: { type: 'value', min: 0, minInterval: 1, name: '频数' },
    series: [{ type: 'custom', renderItem: histogramBar, encode: { x: [0, 1], y: 2 }, data: bins.map(({ left, right, count }) => [left, right, count]) }],
  }
  return <div className="compass-histogram">
    <h4>{sample.label} · 直方图</h4>
    {single ? <p className="tool-note">观测值都集中在 {number(single.left)}，频数 {single.count}。</p>
      : <Plot option={option} description={`${sample.label}的频数直方图。横轴为观测值，纵轴为频数。`} />}
    <details><summary>查看分组频数</summary><table className="tool-table">
      <caption className="compass-sr-only">{sample.label}的直方图分组</caption>
      <thead><tr><th scope="col">分组范围</th><th scope="col">频数</th></tr></thead>
      <tbody>{bins.map(({ left, right, count }, index) => <tr key={left}>
        <th scope="row">[{number(left)}, {number(right)}{index === bins.length - 1 ? ']' : ')'}</th><td>{count}</td>
      </tr>)}</tbody>
    </table></details>
  </div>
}

function DensityPlot({ density, mode }: { density: NonNullable<CsvResult['density']>; mode: Conditions['goal'] }) {
  const left = density.x[0]
  const right = density.x[density.x.length - 1]
  const outside = (value: number) => value < left || value > right
  const points = (curve: Curve) => curve.x.map((x, index) => [x, curve.y[index]])
  const fill = (tail: Curve, color: string) => ({
    type: 'line', data: points(tail), showSymbol: false, silent: true,
    lineStyle: { opacity: 0 }, areaStyle: { color, origin: 0 },
  })
  const option = {
    animation: false,
    grid: { left: 48, top: 27, right: 14, bottom: 39 },
    xAxis: { type: 'value', min: left, max: right, name: '统计量', nameLocation: 'middle', nameGap: 24, axisLabel: { hideOverlap: true } },
    yAxis: { type: 'value', min: 0, name: '密度' },
    series: [
      ...density.critical_tails.map((tail) => fill(tail, 'rgba(173, 83, 45, .21)')),
      ...density.p_value_tails.map((tail) => fill(tail, 'rgba(36, 94, 154, .25)')),
      {
        type: 'line', data: points(density), showSymbol: false, lineStyle: { color: teal, width: 2 },
        markLine: {
          symbol: 'none', label: { show: false },
          data: [
            ...density.critical.filter((value) => !outside(value)).map((xAxis) => ({ xAxis, lineStyle: { color: orange, type: 'dashed' } })),
            ...(density.statistic === null || outside(density.statistic) ? [] : [{ xAxis: density.statistic, lineStyle: { color: blue, type: 'solid', width: 2 } }]),
          ],
        },
      },
    ],
  }
  const criticalLabel = mode === 'test' ? '拒绝域' : '临界尾部'
  return <section className="tool-results">
    <h4>{mode === 'test' ? '零假设下的抽样分布' : '枢轴量的抽样分布'} · {density.label}</h4>
    <Plot option={option} description={`${density.label}密度曲线。橙色标出${criticalLabel}，蓝色标出观测统计量和 p 值尾部（如适用）。`} />
    <ul className="compass-legend">
      {density.critical.length > 0 && <li><span className="compass-swatch critical" />{criticalLabel} · 临界值 {density.critical.map((value) => `${number(value)}${outside(value) ? '（图外）' : ''}`).join('、')}</li>}
      {density.statistic !== null && <li><span className="compass-swatch observed" />观测统计量 {number(density.statistic)}{outside(density.statistic) ? '（图外）' : ''}</li>}
      {mode === 'test' && density.p_value_tails.length > 0 && <li><span className="compass-swatch probability" />p 值对应尾部{density.p_value_tails.every((tail) => tail.x.length === 0) ? '（图外）' : ''}</li>}
    </ul>
  </section>
}

function Metric({ label, value }: { label: string; value: string | number }) {
  return <div><dt>{label}</dt><dd>{value}</dd></div>
}

function CsvResults({ data, mode, onSource }: { data: CsvResult; mode: Conditions['goal']; onSource: (page: number) => void }) {
  const inference = data.inference
  const [lower, upper] = inference?.confidence_interval ?? [null, null]
  const positiveParameter = data.compass.method?.id === 'chi_square' || data.compass.method?.id === 'variance_f'
  return <div className="compass-view" aria-label="CSV 分析结果">
    <section className="tool-results">
      <h4>样本分布与前提诊断</h4>
      {data.summaries.map((sample) => <div className="compass-sample" key={sample.label}>
        <dl className="tool-metrics" aria-label={`${sample.label}的样本摘要`}>
          <Metric label="样本量" value={sample.n} /><Metric label="均值" value={number(sample.mean)} />
          <Metric label="样本方差" value={number(sample.variance)} /><Metric label="中位数" value={number(sample.median)} />
        </dl>
        <Histogram sample={sample} />
      </div>)}
      {data.diagnostics.length > 0 && <div className="compass-tests" aria-label="前提检验结果">
        {data.diagnostics.map((test) => <div key={`${test.name}-${test.label}`}>
          <h4>{test.name === 'shapiro' ? `${test.label.split(' · ')[0]} · 正态性检查` : test.name === 'levene' ? '方差相等检查' : test.label}</h4>
          <small className="tech-note">{test.name === 'shapiro' ? 'Shapiro–Wilk' : test.name === 'levene' ? 'Levene（以中位数为中心）' : ''}</small>
          <p className="compass-test-numbers">统计量 {number(test.statistic)} <span>p = {number(test.p_value)}</span></p>
          <p className="tool-note"><MathText text={test.interpretation} /></p>
        </div>)}
      </div>}
      {data.warnings.length > 0 && <ul className="compass-bullets compass-warnings">
        {data.warnings.map((warning) => <li key={warning}><MathText text={warning} /></li>)}
      </ul>}
    </section>
    <MethodResult data={data.compass} onSource={onSource} showTemplate={!inference} />
    {inference && <section className="tool-results">
      <h4>推断结果</h4>
      <dl className="tool-metrics">
        <Metric label="点估计" value={number(inference.estimate)} />
        {inference.statistic !== null && <Metric label="统计量" value={number(inference.statistic)} />}
        {inference.df !== null && <Metric label="自由度" value={Array.isArray(inference.df) ? inference.df.map(number).join('、') : number(inference.df)} />}
        {inference.p_value !== null && <Metric label="p 值" value={number(inference.p_value)} />}
        <Metric label="置信区间" value={`${lower === null ? '(−∞' : positiveParameter && lower === 0 ? '(0' : `[${number(lower)}`}, ${upper === null ? '+∞)' : `${number(upper)}]`}`} />
      </dl>
      <p><MathText text={inference.conclusion} /></p>
      {inference.steps.length > 0 && <><h4>规范作答</h4><Steps steps={inference.steps} /></>}
    </section>}
    {data.density && <DensityPlot density={data.density} mode={mode} />}
    {data.alternatives.length > 0 && <section className="tool-results">
      <h4>用数据排序做对照检验</h4>
      <div className="compass-tests">
        {data.alternatives.map((test) => <div key={test.name}>
          <h4>{test.name.includes('Wilcoxon') ? '对成对差值做符号秩检验' : '比较两组数据的秩次'}</h4>
          <small className="tech-note">{test.name}</small>
          <p className="compass-test-numbers">统计量 {number(test.statistic)} <span>p = {number(test.p_value)}</span></p>
          <p><MathText text={test.hypothesis} /></p><p className="tool-note"><MathText text={test.interpretation} /></p>
        </div>)}
      </div>
    </section>}
  </div>
}

function CsvPanel({ onSource, active }: { onSource: (page: number) => void; active: boolean }) {
  const [value, setValue] = useState(csvDefaults)
  const [csv, setCsv] = useState('')
  const [header, setHeader] = useState(true)
  const [example, setExample] = useState<(typeof examples)[number]>()
  const [nullValue, setNullValue] = useState('')
  const [sigma1, setSigma1] = useState('')
  const [sigma2, setSigma2] = useState('')
  const [data, setData] = useState<CsvResult>()
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const [fileLoading, setFileLoading] = useState(false)
  const running = useRef<AbortController>(null)
  const fileRevision = useRef(0)
  const knownSigma = value.parameter === 'mean' && value.sigma_known === 'yes'
  const twoKnown = knownSigma && value.design === 'independent'

  useEffect(() => () => {
    running.current?.abort()
    fileRevision.current += 1
  }, [])

  function clearAnalysis() {
    running.current?.abort()
    setPending(false)
    setData(undefined)
    setError('')
  }

  function changeText(text: string) {
    fileRevision.current += 1
    setFileLoading(false)
    setExample(undefined)
    setCsv(text)
    clearAnalysis()
  }

  function loadExample(sample: (typeof examples)[number]) {
    changeText([sample.headers.join(','), ...sample.first.map((item, index) => `${item},${sample.second[index]}`)].join('\n'))
    setExample(sample)
    setHeader(true)
    setValue({ ...compassDefaults, design: 'independent', normality: sample.normality, equal_variance: sample.equal_variance })
    setNullValue('')
    setSigma1('')
    setSigma2('')
  }

  async function upload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0]
    event.currentTarget.value = ''
    if (!file) return
    clearAnalysis()
    const revision = ++fileRevision.current
    if (file.size > maxCsvBytes) {
      setFileLoading(false)
      setError('CSV 文件不能超过 1 MB。')
      return
    }
    setFileLoading(true)
    try {
      const text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer())
      if (revision === fileRevision.current) changeText(text)
    } catch {
      if (revision === fileRevision.current) {
        setError('无法读取文件，请将 CSV 保存为 UTF-8 编码后再试。')
        setFileLoading(false)
      }
    }
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    clearAnalysis()
    if (!(value.alpha > 0 && value.alpha < 1)) {
      setError('α 必须大于 0 且小于 1。')
      return
    }
    if ((knownSigma && sigma1 !== '' && Number(sigma1) <= 0) || (twoKnown && sigma2 !== '' && Number(sigma2) <= 0)) {
      setError('填写的总体标准差必须为正。')
      return
    }
    if (new TextEncoder().encode(csv).length > maxCsvBytes) {
      setError('CSV 数据不能超过 1 MB。')
      return
    }
    const controller = new AbortController()
    running.current = controller
    setPending(true)
    try {
      const result = await request<CsvResult>('/api/tools/csv-check', JSON.stringify({
        ...value, csv, header,
        ...(value.goal === 'test' && nullValue !== '' && { null_value: Number(nullValue) }),
        ...(knownSigma && sigma1 !== '' && { sigma1: Number(sigma1) }),
        ...(twoKnown && sigma2 !== '' && { sigma2: Number(sigma2) }),
      }), controller.signal)
      if (!controller.signal.aborted) setData(result)
    } catch (err) {
      if (!controller.signal.aborted) setError(errorMessage(err))
    } finally {
      if (!controller.signal.aborted) setPending(false)
    }
  }

  return <div className="compass-view">
    <form className="compass-view" aria-label="CSV 数据检验" onSubmit={analyze}>
      <section className="tool-section">
        <h4>导入观测数据</h4>
        <p className="tool-note" id="compass-csv-format">UTF-8、逗号分隔，最多 1 MB 和 5,000 个观测行。单样本一列，双样本两列。长度不同的独立样本仅在较短列末留空，保留逗号。成对样本同一行对应同一对象，两列均需填写。</p>
        <div className="tool-picker" role="group" aria-label="合成教学样例">
          {examples.map((sample) => <button className="secondary" type="button" key={sample.key}
            aria-pressed={sample.key === example?.key} onClick={() => loadExample(sample)}>{sample.title}</button>)}
        </div>
        {example && <p className="tool-note">合成教学样例。{example.context}</p>}
        <label className="compass-csv-field">粘贴 CSV<textarea rows={6} required spellCheck={false} value={csv} aria-describedby="compass-csv-format"
          placeholder={'样本 A,样本 B\n12.3,13.1\n12.8,13.4'} onChange={(event) => changeText(event.target.value)} /></label>
        <div className="compass-file-row">
          <label className="compass-file">读取 CSV 文件<input type="file" accept=".csv,text/csv" onChange={(event) => void upload(event)} /></label>
          <label className="compass-header-check"><input type="checkbox" checked={header} onChange={(event) => { setHeader(event.target.checked); clearAnalysis() }} />首行是列名</label>
        </div>
        {fileLoading && <p className="tool-note" role="status">正在读取文件…</p>}
      </section>
      <section className="tool-section">
        <h4>研究设计与推断设置</h4>
        <p className="tool-note">根据采样过程选择研究设计。先保留未确定的前提可查看样本诊断，再结合设计和图形判断。</p>
        <ConditionFields value={value} csv change={(conditions) => { setValue(conditions); clearAnalysis() }} />
        <div className="tool-form">
          {value.goal === 'test' && <label>原假设参数值<input type="number" step="any" value={nullValue}
            placeholder={value.parameter === 'mean' ? '默认 0' : '默认 1'} onChange={(event) => { setNullValue(event.target.value); clearAnalysis() }} /></label>}
          {knownSigma && <label>{value.design === 'paired' ? '差值总体标准差 σ' : twoKnown ? '第一列总体标准差 σ₁' : '总体标准差 σ'}
            <input type="number" step="any" value={sigma1} onChange={(event) => { setSigma1(event.target.value); clearAnalysis() }} /></label>}
          {twoKnown && <label>第二列总体标准差 σ₂<input type="number" step="any" value={sigma2}
            onChange={(event) => { setSigma2(event.target.value); clearAnalysis() }} /></label>}
        </div>
        {value.parameter === 'mean' && (value.design === 'independent' || value.design === 'paired') &&
          <p className="tool-note">均值差按第一列减第二列计算。</p>}
        {value.design === 'independent' && value.parameter === 'variance' &&
          <p className="tool-note">方差比按第一列除以第二列计算。</p>}
        <button className="jump compass-run" disabled={pending || fileLoading}>{pending ? '正在分析…' : '分析 CSV'}</button>
        {pending && <p className="tool-note" role="status">正在检查前提和计算统计量…</p>}
        {error && <p className="tool-error" role="alert">{error}</p>}
      </section>
    </form>
    {active && data && <CsvResults data={data} mode={value.goal} onSource={onSource} />}
  </div>
}

export function CompassPanel({ onSource }: { onSource: (page: number) => void }) {
  const [view, setView] = useState<'decision' | 'csv'>('decision')
  return <section className="tool-panel compass-panel" aria-label="统计决策罗盘">
    <header className="tool-section">
      <h3>统计决策罗盘</h3>
      <p className="tool-note">课外扩展 · 实验报告工具（非期末笔试考点）</p>
    </header>
    <div className="tool-picker"><Segmented items={[
      { id: 'decision', title: '题设罗盘' }, { id: 'csv', title: 'CSV 前提体检' },
    ]} value={view} onChange={setView} label="罗盘工作区" prefix="compass-tab" /></div>
    <div id="compass-tab-panel" role="tabpanel" aria-labelledby={`compass-tab-${view}`}>
      <div hidden={view !== 'decision'}><CompassDecision onSource={onSource} /></div>
      <div hidden={view !== 'csv'}><CsvPanel onSource={onSource} active={view === 'csv'} /></div>
    </div>
  </section>
}

export default CompassPanel
