import { useEffect, useEffectEvent, useRef, useState, type FormEvent } from 'react'
import type { FlipperPreset } from './FlipperPanel'
import { ImageInput } from './ImageInput'
import { MathText } from './MathText'
import { ThinkingOrb } from './workbench-ui'
import './diagnosis-panel.css'

type Mode = 'multi' | 'single'
type LabLaunch = {
  lab: 'bayes' | 'monty-hall' | 'ci-coverage' | 'power' | 'sampling' | 'distribution'
  params: Record<string, number | boolean | string>
}
type Sample = { requestId: number; case?: string; problem: string; derivation: string; parameters?: Record<string, number | boolean | string> }
type PanelProps = {
  sessionId: string | null
  mode: Mode
  sample?: Sample
  samples?: { id: string; title: string }[]
  onSample?: (id: string) => void
  samplePending?: boolean
  modelUnavailable?: boolean
  focusRetest?: string
  onSource: (page: number, title?: string) => void
  onLab: (launch: LabLaunch) => void
  onFlipper: (launch: Omit<FlipperPreset, 'requestId'>) => void
  onAttempt: () => void
  onDiagnosed: () => void
}
type Source = {
  id: string; title: string; number?: string; printed_page: number; pdf_page: number
  verified: boolean; conditions?: string[]
}
type Status = 'green' | 'red' | 'yellow' | 'unverified'
type AuditRow = {
  line: number; text: string; status: Status; reason: string; error_code?: string | null
  audit_source?: 'extended_symbolic' | 'model_assisted'; verified_by_code?: boolean
  checked_value?: string; code_conclusion?: string
  model_judgment?: { source: string; text?: string | null; proposed_status?: Status | null }
}
type Verification = {
  badge: string; N: number; n_eff: number; wilson_width: number | null; width_limit: number
  needed_n_eff: number; needed_N: number; limitation: string; initial_badge?: string; revision?: string
  event?: string; analytic_probability?: number; analytic_answer?: Record<string, unknown>
  estimate?: number | null; wilson_95?: [number, number] | null; conflict_review?: string[]
  simulation_details?: Record<string, unknown>
  checks?: Record<'alpha' | 'power', { badge: string; analytic_probability: number; estimate: number; wilson_95: [number, number] }>
  summary_check?: 'alpha' | 'power'
}
type Answer = string | number | boolean
type VariantField = { id: string; label: string; type?: 'number' | 'boolean'; choices?: Record<string, string> }
type Variant = { id: string; prompt: string; fields: VariantField[] }
type Attempt = {
  correct: boolean; independent: boolean; confidence: number | null; answer: Record<string, Answer>
  step_results: { id: string; correct: boolean; expected: Answer }[]
}
type Hint = { run_id: string; level: number; text: string; verification?: Verification | null }
type Diagnosis = {
  run_id: string; mode: Mode; case: string | null; first_question: string; hint_level: number
  audit: { first_error_line: number | null; steps: AuditRow[] }
  textbook: { case_reference?: Source | null; matches: Source[]; prerequisites: Source[] }
  verification: Verification | null; variant: Variant | null; lab_context?: LabLaunch | null
  flipper_context?: Omit<FlipperPreset, 'requestId'> | null
  retest_only?: boolean
  hints?: Hint[]; attempt?: Attempt | null
}
type TraceEvent = {
  id: number; actor: string; mode: Mode; event: string; duration_ms: number
  arguments: unknown; output: unknown; tokens: unknown; revision: unknown
}
type Run = { diagnosis: Diagnosis; problem: string; fresh?: boolean }
type SessionMessage = { role: string; content: { run_id?: string; problem?: string; audit?: unknown } }

const statusLabels: Record<Status, string> = { green: '等价成立', red: '明确错误', yellow: '缺少前提', unverified: '未检验' }
const modeLabels: Record<Mode, string> = { multi: '多 Agent', single: '单 Agent' }
const hintLabels = ['检查已知条件', '回看公式或分布', '关键方程', '完整推导与结果']
const confidenceOptions = [0.6, 0.8, 0.95] as const
const metricLabels: Record<string, string> = {
  exact_probability: '精确概率', conditioning_probability: '条件事件概率', n: '样本量', df: '自由度',
  threshold: '阈值', expected_variance_n_minus_1: '分母为 n−1 的方差期望',
  expected_variance_n: '分母为 n 的方差期望', expected_variance_ratio: '方差期望之比',
  sample_mean: '样本均值', population_std: '总体标准差', sample_std: '样本标准差',
  critical_value: '临界值', half_width: '区间半宽', interval: '置信区间',
  nominal_confidence: '给定的置信水平', actual_coverage: '理论覆盖率',
  mean_variance_n_minus_1: '分母为 n−1 的模拟方差均值', mean_variance_n: '分母为 n 的模拟方差均值',
}
const traceLabels: Record<string, string> = {
  plan: '判断题型', search_textbook: '检索教材', audit_steps: '审计步骤', teaching_plan: '生成提示计划',
  verify_case: '双校验', public_variant: '准备变式', grade_variant: '分步判题', hint: '展开提示',
  model_request: '模型请求', model_response: '模型响应', revision: '修订', conflict_review: '检查差异',
}

async function request<T>(url: string, signal: AbortSignal, body?: object): Promise<T> {
  const response = await fetch(url, {
    signal,
    ...(body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}),
  })
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = payload?.detail
    const message = typeof detail === 'string' ? detail
      : Array.isArray(detail) ? detail.map((item) => item.msg).filter(Boolean).join('。')
      : detail?.message
    throw new Error(message || `请求失败（HTTP ${response.status}）。`)
  }
  return payload as T
}

function errorText(error: unknown, fallback: string) {
  return error instanceof Error && error.name !== 'TypeError' ? error.message : fallback
}

function numberedSteps(lines: string[]) {
  const seen = new Set<number>()
  return lines.map((step) => {
    const match = /^[ \t]*(?:\(\s*(\d+)\s*\)|（\s*(\d+)\s*）|(\d+)\s*[.．、)）:：])[ \t]*(.+)$/.exec(step)
    const line = Number(match?.[1] ?? match?.[2] ?? match?.[3])
    if (!match || !Number.isInteger(line) || line < 1 || line > 64 || seen.has(line)) {
      throw new Error('每行请用「1. 推导内容」格式。编号须在 1–64 之间且不能重复。')
    }
    seen.add(line)
    return { line, text: match[4] }
  })
}

function verifiedSources(book: Diagnosis['textbook']) {
  return [...new Map([book.case_reference, ...book.matches]
    .filter((item): item is Source => item?.verified === true)
    .map((item) => [item.id, item])).values()]
}

function relatedLab(row: AuditRow, context?: LabLaunch | null): LabLaunch | undefined {
  if (!context || (row.status !== 'red' && row.status !== 'yellow')) return
  if (context.lab === 'sampling' && row.error_code === 'sampling_binomial') return context
  if (context.lab === 'power' && ['test_critical_tail', 'test_error_type', 'p_value_definition'].includes(row.error_code ?? '')) return context
  if (context.lab === 'distribution' && ['inverse_jacobian', 'transform_branches', 'extrema_event'].includes(row.error_code ?? '')) return context
  if (context.lab === 'bayes' && (row.error_code === 'event_independence' || row.error_code === 'conditional_direction')) {
    return { ...context, params: { ...context.params, compare: true } }
  }
  const counterfactuals: Record<string, string> = {
    unknown_variance_z: 'z', wrong_degrees_of_freedom: 'wrong_df', sample_variance_n: 'biased_variance',
  }
  const counterfactual = counterfactuals[row.error_code ?? '']
  if (context.lab === 'ci-coverage' && counterfactual) return { ...context, params: { ...context.params, counterfactual } }
}

function displayValue(value: unknown): string {
  if (typeof value === 'number') return value.toLocaleString('zh-CN', { maximumSignificantDigits: 8 })
  if (typeof value === 'boolean') return value ? '是' : '否'
  if (Array.isArray(value)) return `[${value.map(displayValue).join('，')}]`
  return typeof value === 'string' ? value : '—'
}

function VerificationCard({ verification, complete }: { verification: Verification; complete: boolean }) {
  const insufficient = verification.badge === '有效样本不足'
  const metrics: [string, unknown][] = [
    ['总模拟次数 N', verification.N], ['有效样本数 n_eff', verification.n_eff],
    ['模拟 95% 波动区间全宽', verification.wilson_width], ['精度门限（全宽）', verification.width_limit],
  ]
  if (insufficient) metrics.push(['预计所需有效样本', verification.needed_n_eff], ['预计所需总模拟次数', verification.needed_N])
  if (complete) metrics.push(['理论概率', verification.analytic_probability], ['模拟估计', verification.estimate], ['模拟 95% 波动区间', verification.wilson_95])
  const computed = { ...verification.analytic_answer, ...verification.simulation_details }
  const computedMetrics = complete ? Object.entries(computed).filter(([key]) => key in metricLabels) : []
  const tone = verification.badge === '模拟与理论相容' ? 'green' : verification.badge === '差异待核对' ? 'red' : 'yellow'
  return (
    <section className="diagnosis-card diagnosis-verify">
      <div className="diagnosis-section-head"><h3>解析与模拟双校验</h3><span className={`diagnosis-badge ${tone}`}>{verification.badge}</span></div>
      {complete && verification.event && <p><MathText text={verification.event} /></p>}
      <dl className="diagnosis-metrics">
        {metrics.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{displayValue(value)}</dd></div>)}
        {computedMetrics.map(([key, value]) => <div key={key}><dt>{metricLabels[key]}</dt><dd>{displayValue(value)}</dd></div>)}
      </dl>
      {verification.summary_check && <p className="diagnosis-note">上方区间对应{verification.summary_check === 'alpha' ? '第一类错误率' : '备择点的拒绝概率'}。</p>}
      {complete && verification.checks && <dl className="diagnosis-metrics">
        {([['alpha', '第一类错误率 α'], ['power', '功效 1−β']] as const).map(([key, label]) => {
          const check = verification.checks![key]
          return <div key={key}><dt>{label}</dt><dd>{check.badge} · 理论 {displayValue(check.analytic_probability)} · 模拟 {displayValue(check.estimate)} · Wilson {displayValue(check.wilson_95)}</dd></div>
        })}
      </dl>}
      {insufficient && <p className="diagnosis-note">有效样本数尚不足以判断模拟与理论是否相容。</p>}
      {verification.revision && <p className="diagnosis-note">{verification.initial_badge && `初次校验为「${verification.initial_badge}」。`}{verification.revision}</p>}
      {verification.conflict_review?.length ? <p className="diagnosis-note">待核对项目为{verification.conflict_review.join('、')}。</p> : null}
      <p className="diagnosis-note"><MathText text={verification.limitation} /></p>
    </section>
  )
}

function SourceList({ items, onSource }: { items: Source[]; onSource: PanelProps['onSource'] }) {
  return <ul className="diagnosis-sources">{items.map((item) => (
    <li key={item.id}>
      <button type="button" onClick={() => onSource(item.pdf_page, item.title)}>
        <span>{item.number && `${item.number} `}<MathText text={item.title} /></span>
        <small>印刷 P.{item.printed_page} · PDF {item.pdf_page} <span aria-hidden="true">↗</span></small>
      </button>
      {item.conditions?.map((condition) => <p className="diagnosis-note" key={condition}><MathText text={condition} /></p>)}
    </li>
  ))}</ul>
}

function Trace({ sessionPath, runId, hintLevel, hasAttempt }: {
  sessionPath: string; runId: string; hintLevel: number; hasAttempt: boolean
}) {
  const [open, setOpen] = useState(false)
  const [retry, setRetry] = useState(0)
  const [trace, setTrace] = useState<{ events: TraceEvent[] } | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    setTrace(null)
    setError('')
    request<{ events: TraceEvent[] }>(`${sessionPath}/trace?run_id=${encodeURIComponent(runId)}`, controller.signal)
      .then((result) => { if (!controller.signal.aborted) setTrace(result) })
      .catch((reason: unknown) => { if (!controller.signal.aborted) setError(errorText(reason, '运行轨迹读取失败。')) })
    return () => controller.abort()
  }, [open, sessionPath, runId, hintLevel, hasAttempt, retry])

  return (
    <details className="diagnosis-card diagnosis-trace" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>运行轨迹 {trace && <small>{trace.events.length} 条</small>}</summary>
      {open && !trace && !error && <p role="status" className="diagnosis-note">正在读取运行轨迹…</p>}
      {error && <p role="alert">{error} <button type="button" className="diagnosis-text-button" onClick={() => setRetry(retry + 1)}>重试</button></p>}
      {trace && !trace.events.length && <p className="diagnosis-note">暂无运行轨迹。</p>}
      {trace?.events.map((event) => (
        <details key={event.id} className="diagnosis-trace-event">
          <summary>{event.actor} · {traceLabels[event.event] ?? event.event}<small>{displayValue(event.duration_ms)} ms</small></summary>
          <p className="diagnosis-note">{modeLabels[event.mode]} · Token 用量 {event.tokens == null ? '未返回' : typeof event.tokens === 'number' ? event.tokens : '见下方'}</p>
          {([
            ['参数摘要', event.arguments], ['输出摘要', event.output], ['Token 明细', typeof event.tokens === 'object' ? event.tokens : null],
            ['修订依据', event.revision],
          ] as [string, unknown][]).filter(([, value]) => value != null).map(([label, value]) => (
            <div className="diagnosis-trace-data" key={label}><strong>{label}</strong><pre>{typeof value === 'string' ? value : JSON.stringify(value, null, 2)}</pre></div>
          ))}
        </details>
      ))}
    </details>
  )
}

function VariantCard({ variant, attempt, busy, error, onSubmit }: {
  variant: Variant; attempt: Attempt | null; busy: boolean; error?: string
  onSubmit: (answers: Record<string, Answer>, confidence: number) => void
}) {
  const [answers, setAnswers] = useState<Record<string, string>>({})
  const [confidence, setConfidence] = useState<number>()
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!confidence || variant.fields.some((field) => !answers[field.id]?.trim())) return
    onSubmit(Object.fromEntries(variant.fields.map((field) => [
      field.id, field.type === 'boolean' ? answers[field.id] === 'yes' : answers[field.id].trim(),
    ])), confidence)
  }
  const fields = new Map(variant.fields.map((field) => [field.id, field]))
  function readable(id: string, answer: Answer | undefined) {
    return fields.get(id)?.choices?.[String(answer)] ?? displayValue(answer)
  }
  return (
    <section className="diagnosis-card diagnosis-variant" id="diagnosis-variant" tabIndex={-1}>
      <div className="diagnosis-section-head"><h3>换条件复测</h3><span className="diagnosis-badge unverified">无提示</span></div>
      <p><MathText text={variant.prompt} /></p>
      {attempt ? (
        <div className="diagnosis-attempt" aria-live="polite">
          <div className="diagnosis-section-head">
            <strong>{attempt.correct ? '全部答对' : '有步骤答错'}</strong>
            <span className={`diagnosis-badge ${attempt.independent ? 'green' : 'unverified'}`}>{attempt.independent ? '已计入掌握度' : '辅导记录'}</span>
          </div>
          {attempt.confidence != null && <p className="diagnosis-note">把握程度 {Math.round(attempt.confidence * 100)}%</p>}
          <ul className="diagnosis-attempt-steps">
            {attempt.step_results.map((step) => <li key={step.id}>
              <span><MathText text={fields.get(step.id)?.label ?? step.id} /></span>
              <span className={`diagnosis-badge ${step.correct ? 'green' : 'red'}`}>{step.correct ? '正确' : '需要订正'}</span>
              {!step.correct && <small>你的答案 <MathText text={readable(step.id, attempt.answer?.[step.id])} literal /> · 参考答案 <MathText text={readable(step.id, step.expected)} /></small>}
            </li>)}
          </ul>
        </div>
      ) : (
        <form className="diagnosis-variant-form" onSubmit={submit}>
          <div className="diagnosis-fields">
            {variant.fields.map((field) => {
              const choices = field.choices ?? (field.type === 'boolean' ? { yes: '是', no: '否' } : null)
              const value = answers[field.id] ?? ''
              const set = (value: string) => setAnswers((previous) => ({ ...previous, [field.id]: value }))
              return <label className="diagnosis-field" key={field.id}>
                <span><MathText text={field.label} /></span>
                {choices ? <select required disabled={busy} value={value} onChange={(event) => set(event.target.value)}>
                  <option value="">请选择</option>{Object.entries(choices).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
                </select> : <input required disabled={busy} maxLength={48} value={value} placeholder="小数或分数" onChange={(event) => set(event.target.value)} />}
              </label>
            })}
          </div>
          <fieldset className="diagnosis-confidence" disabled={busy}>
            <legend>把握程度</legend>
            {confidenceOptions.map((value) => (
              <label key={value}><input type="radio" name={`confidence-${variant.id}`} required checked={value === confidence} onChange={() => setConfidence(value)} />{Math.round(value * 100)}%</label>
            ))}
          </fieldset>
          {error && <p role="alert" className="diagnosis-alert">{error}</p>}
          <button type="submit" className="diagnosis-primary" disabled={busy}>{busy ? '正在判题…' : '提交独立复测'}</button>
        </form>
      )}
    </section>
  )
}

function RunDetails({ run, sessionPath, onSource, onLab, onFlipper, onAttempt, focusVariant }: Pick<PanelProps, 'onSource' | 'onLab' | 'onFlipper' | 'onAttempt'> & { run: Run; sessionPath: string; focusVariant: boolean }) {
  const [diagnosis, setDiagnosis] = useState(run.diagnosis)
  const [hints, setHints] = useState<Hint[]>([])
  const [attempt, setAttempt] = useState<Attempt | null>(null)
  const [restore, setRestore] = useState(run.fresh ? 'ready' : 'loading')
  const [restoreError, setRestoreError] = useState('')
  const [retry, setRetry] = useState(0)
  const [pending, setPending] = useState<'hint' | 'attempt' | null>(null)
  const [error, setError] = useState<{ kind: 'hint' | 'attempt'; message: string } | null>(null)
  const activeRequest = useRef<AbortController | null>(null)
  const path = `${sessionPath}/diagnoses/${encodeURIComponent(run.diagnosis.run_id)}`
  const showInitialSource = useEffectEvent(() => {
    const source = verifiedSources(run.diagnosis.textbook)[0]
    if (source) onSource(source.pdf_page, source.title)
  })
  useEffect(() => { if (!run.diagnosis.retest_only) showInitialSource() }, [])
  useEffect(() => () => activeRequest.current?.abort(), [])
  useEffect(() => {
    if (focusVariant && restore === 'ready') document.getElementById('diagnosis-variant')?.focus()
  }, [focusVariant, restore])
  useEffect(() => {
    if (run.fresh) return
    const controller = new AbortController()
    setRestore('loading')
    request<Diagnosis>(path, controller.signal).then((result) => {
      if (controller.signal.aborted) return
      setDiagnosis(result)
      setHints([...new Map((result.hints ?? []).map((hint) => [hint.level, hint])).values()].sort((a, b) => a.level - b.level))
      setAttempt(result.attempt ?? null)
      setRestore('ready')
    }).catch((reason: unknown) => {
      if (controller.signal.aborted) return
      setRestoreError(errorText(reason, '诊断记录恢复失败。'))
      setRestore('error')
    })
    return () => controller.abort()
  }, [path, retry, run.fresh])

  const hintLevel = Math.max(diagnosis.hint_level, ...hints.map((hint) => hint.level))
  const completeVerification = hints.find((hint) => hint.level === 4)?.verification
  const verification = completeVerification ?? diagnosis.verification
  const sources = verifiedSources(diagnosis.textbook)
  const sourceIds = new Set(sources.map((source) => source.id))
  const prerequisites = diagnosis.textbook.prerequisites.filter((item) => item.verified === true && !sourceIds.has(item.id))
  const firstError = diagnosis.audit.first_error_line
  const awaitingPremise = diagnosis.audit.steps.some((row) => row.status === 'yellow')
  const monty = diagnosis.lab_context?.lab === 'monty-hall' ? diagnosis.lab_context : null
  const flipper = diagnosis.flipper_context
  const flipperLine = firstError ?? diagnosis.audit.steps.find((row) => row.status === 'yellow')?.line

  async function record(kind: 'hint' | 'attempt', body: object) {
    if (activeRequest.current || restore !== 'ready') return
    const controller = new AbortController()
    activeRequest.current = controller
    setPending(kind)
    setError(null)
    try {
      if (kind === 'hint') {
        const hint = await request<Hint>(`${path}/hints`, controller.signal, body)
        if (controller.signal.aborted) return
        setHints((items) => [...items.filter((item) => item.level !== hint.level), hint].sort((a, b) => a.level - b.level))
      } else {
        const record = await request<Attempt>(`${path}/attempts`, controller.signal, body)
        if (controller.signal.aborted) return
        setAttempt(record)
        onAttempt()
      }
    } catch (reason) {
      if (!controller.signal.aborted) setError({ kind, message: errorText(reason, kind === 'hint' ? '提示读取失败。' : '复测提交失败。') })
    } finally {
      activeRequest.current = null
      if (!controller.signal.aborted) setPending(null)
    }
  }

  if (diagnosis.retest_only) return <div className="diagnosis-results">
    {restore === 'loading' && <p role="status" className="diagnosis-note">正在读取独立复测…</p>}
    {restore === 'error' && <p className="diagnosis-alert" role="alert">{restoreError} <button type="button" className="diagnosis-text-button" onClick={() => setRetry(retry + 1)}>重试</button></p>}
    {restore === 'ready' && diagnosis.variant && <VariantCard variant={diagnosis.variant} attempt={attempt} busy={pending !== null}
      error={error?.kind === 'attempt' ? error.message : undefined}
      onSubmit={(answers, confidence) => void record('attempt', { answers, confidence, used_hint: false })} />}
  </div>

  return (
    <div className="diagnosis-results">
      <section className="diagnosis-card" aria-labelledby="diagnosis-audit-heading">
        <div className="diagnosis-section-head"><h3 id="diagnosis-audit-heading">逐行符号审计</h3><span className="diagnosis-note">{modeLabels[diagnosis.mode]}</span></div>
        {run.problem && <details className="diagnosis-original"><summary>已提交题目</summary><p><MathText text={run.problem} literal /></p></details>}
        <p className={firstError != null ? 'diagnosis-first-error' : 'diagnosis-note'}>
          {firstError != null ? `首错在第 ${firstError} 行` : awaitingPremise ? '有步骤需要补充前提。' : diagnosis.audit.steps.length ? '暂未发现可确认的错误。' : '暂无可审计的推导步骤。'}
        </p>
        <ol className="diagnosis-audit-list">
          {diagnosis.audit.steps.map((row) => {
            const lab = monty ? (row.line === firstError ? monty : undefined) : relatedLab(row, diagnosis.lab_context)
            const auditSource = row.audit_source === 'model_assisted'
              ? (row.verified_by_code === true ? 'AI 逻辑核查 + 代码验算' : 'AI 逻辑核查')
              : row.audit_source === 'extended_symbolic' ? '符号代码核对' : null
            return <li key={row.line} className={`diagnosis-audit-row ${row.status}${firstError === row.line ? ' is-first-error' : ''}`}>
              <div className="diagnosis-section-head">
                <span className="diagnosis-line">第 {row.line} 行</span>
                <span className="diagnosis-audit-badges">
                  {auditSource && <span className="diagnosis-badge diagnosis-audit-source">{auditSource}</span>}
                  <span className={`diagnosis-badge ${row.status}`}>{statusLabels[row.status]}</span>
                </span>
              </div>
              {row.text && <p className="diagnosis-step-text"><MathText text={row.text} literal block={firstError === row.line} /></p>}
              <p className="diagnosis-note"><MathText text={row.reason} /></p>
              {row.audit_source && (row.code_conclusion || row.checked_value) && <p className="diagnosis-checked">
                <strong>代码核对</strong> <MathText text={row.code_conclusion || row.checked_value || ''} />
              </p>}
              {row.model_judgment && <div className="diagnosis-model">
                <strong>{row.model_judgment.source === 'model_image' ? '模型读图与试算' : '模型转写与试算'}</strong>
                {row.model_judgment.proposed_status && <span> · 试算为「{statusLabels[row.model_judgment.proposed_status]}」</span>}
                {row.model_judgment.text && <p><MathText text={row.model_judgment.text} /></p>}
              </div>}
              {lab && <button type="button" className="diagnosis-text-button" onClick={() => onLab(lab)}>去拓展实验室看演示 <span aria-hidden="true">↗</span></button>}
              {flipper && flipperLine === row.line && <button type="button" className="diagnosis-text-button" onClick={() => onFlipper(flipper)}>
                {Object.keys(flipper.params ?? {}).length ? '打开题干改字仪' : '用改字仪做示例对照'} <span aria-hidden="true">↗</span></button>}
            </li>
          })}
        </ol>
        {monty && firstError == null && <button type="button" className="diagnosis-text-button" onClick={() => onLab(monty)}>去拓展实验室看演示 <span aria-hidden="true">↗</span></button>}
      </section>
      {sources.length > 0 && <section className="diagnosis-card">
        <h3>原书依据</h3><SourceList items={sources} onSource={onSource} />
        {prerequisites.length > 0 && <details className="diagnosis-original"><summary>前置知识</summary><SourceList items={prerequisites} onSource={onSource} /></details>}
      </section>}
      {restore === 'loading' && <p role="status" className="diagnosis-note">正在恢复提示和复测记录…</p>}
      {restore === 'error' && <p className="diagnosis-alert" role="alert">{restoreError} <button type="button" className="diagnosis-text-button" onClick={() => setRetry(retry + 1)}>重试</button></p>}
      {diagnosis.case && restore === 'ready' && <section className="diagnosis-card">
          <div className="diagnosis-section-head"><h3>分级提示</h3><span className="diagnosis-note">{hintLevel} / 4</span></div>
          {hints.map((hint) => <div className="diagnosis-hint" key={hint.level}>
            <strong>第 {hint.level} 级 · {hintLabels[hint.level - 1]}</strong><p><MathText text={hint.text} /></p>
          </div>)}
          {error?.kind === 'hint' && <p role="alert" className="diagnosis-alert">{error.message}</p>}
          {hintLevel < 4 && <button type="button" className="diagnosis-secondary" onClick={() => void record('hint', {})} disabled={pending !== null}>
            {pending === 'hint' ? '正在读取提示…' : `展开第 ${hintLevel + 1} 级提示`}
          </button>}
        </section>}
      {!diagnosis.case && diagnosis.first_question && <section className="diagnosis-card">
        <h3>{firstError != null ? '从首错开始' : '先核对题设'}</h3><p><MathText text={diagnosis.first_question} /></p>
      </section>}
      {verification && <VerificationCard verification={verification} complete={Boolean(completeVerification)} />}
      {restore === 'ready' && diagnosis.variant && <VariantCard variant={diagnosis.variant} attempt={attempt} busy={pending !== null}
        error={error?.kind === 'attempt' ? error.message : undefined}
        onSubmit={(answers, confidence) => void record('attempt', { answers, confidence, used_hint: false })} />}
      <Trace sessionPath={sessionPath} runId={diagnosis.run_id} hintLevel={hintLevel} hasAttempt={Boolean(attempt)} />
    </div>
  )
}

type ImageState =
  | { kind: 'reading' | 'recognizing' }
  | { kind: 'recognized'; name: string }
  | { kind: 'error'; message: string }

function useRecognition<Result extends { source: string }>(target: 'problem' | 'derivation', receive: (result: Result) => void) {
  const [state, setState] = useState<ImageState>()
  const [revision, setRevision] = useState(0)
  const active = useRef<AbortController | null>(null)
  const reading = useRef(false)
  useEffect(() => () => active.current?.abort(), [])

  function reset(keepRecognition = false) {
    active.current?.abort()
    active.current = null
    reading.current = false
    setRevision((value) => value + 1)
    setState((previous) => keepRecognition && previous?.kind === 'recognized' ? previous : undefined)
  }

  function onReading(value: boolean) {
    reading.current = value
    if (value) {
      active.current?.abort()
      active.current = null
      setState({ kind: 'reading' })
    }
  }

  async function onImage(payload: { image_data_url: string }, name: string) {
    const controller = new AbortController()
    active.current = controller
    setState({ kind: 'recognizing' })
    try {
      const result = await request<Result>('/api/tools/ocr-' + target, controller.signal, payload)
      if (controller.signal.aborted) return
      receive(result)
      setState({ kind: 'recognized', name })
    } catch (reason) {
      if (!controller.signal.aborted) onError(errorText(reason, '图片识别失败，请重试。'))
    } finally {
      if (active.current === controller) active.current = null
    }
  }

  function onError(message: string) {
    setState({ kind: 'error', message })
  }

  const busy = state?.kind === 'reading' || state?.kind === 'recognizing'
  return { state, busy, reset, pending: () => reading.current || Boolean(active.current), input: { onReading, onImage, onError, revision } }
}

function ImageStatus({ state, onCancel }: { state?: ImageState; onCancel: () => void }) {
  if (!state) return null
  if (state.kind === 'error') return <p role="alert" className="diagnosis-alert">{state.message}</p>
  if (state.kind === 'recognized') return <p role="status" className="diagnosis-note">已识别 {state.name}，请核对原文。</p>
  return <div className="diagnosis-image-status">
    <p role="status" className="diagnosis-note diagnosis-image-status">
      <ThinkingOrb size={18} busy />{state.kind === 'reading' ? '正在读取图片…' : '正在识别图片…'}
    </p>
    <button type="button" className="diagnosis-text-button" onClick={onCancel}>取消识别</button>
  </div>
}

function DiagnosisSession({ sessionId, mode, sample, samples, onSample, samplePending, modelUnavailable, focusRetest, onSource, onLab, onFlipper, onAttempt, onDiagnosed }: PanelProps) {
  const [problem, setProblem] = useState(sample?.problem ?? '')
  const [derivation, setDerivation] = useState(sample?.derivation ?? '')
  const [preset, setPreset] = useState(sample?.case ? sample : undefined)
  const [format, setFormat] = useState<'raw' | 'numbered'>('raw')
  const [editProblemRaw, setEditProblemRaw] = useState(!sample?.problem)
  const [editDerivationRaw, setEditDerivationRaw] = useState(!sample?.derivation)
  const [recognizedSteps, setRecognizedSteps] = useState<string[] | null>(null)
  const [runs, setRuns] = useState<Run[]>([])
  const [selected, setSelected] = useState('')
  const [loading, setLoading] = useState(Boolean(sessionId))
  const [loadError, setLoadError] = useState('')
  const [reload, setReload] = useState(0)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const submission = useRef<AbortController | null>(null)
  const resultsAnchor = useRef<HTMLDivElement>(null)
  const sessionPath = sessionId ? '/api/sessions/' + encodeURIComponent(sessionId) : ''
  const activeRun = runs.find((run) => run.diagnosis.run_id === selected)
  const problemImage = useRecognition<{ text: string; source: string }>('problem', ({ text }) => {
    if (typeof text !== 'string' || !text.trim()) throw new Error('题目图片识别未返回文字，请重试。')
    setProblem(text)
    setPreset((previous) => previous?.problem.trim() === text.trim() ? previous : undefined)
    setEditProblemRaw(false)
  })
  const derivationImage = useRecognition<{ steps: string[]; source: string }>('derivation', ({ steps }) => {
    if (!Array.isArray(steps) || !steps.length || steps.some((step) => typeof step !== 'string' || !step.trim())) {
      throw new Error('推导图片识别未返回完整步骤，请重试。')
    }
    setRecognizedSteps(steps)
    setDerivation('')
    setEditDerivationRaw(false)
  })

  const loadSample = useEffectEvent((next: Sample) => {
    problemImage.reset()
    derivationImage.reset()
    setProblem(next.problem)
    setDerivation(next.derivation)
    setPreset(next.case ? next : undefined)
    setEditProblemRaw(!next.problem)
    setEditDerivationRaw(!next.derivation)
    setRecognizedSteps(null)
    setFormat('raw')
    setError('')
  })
  useEffect(() => {
    if (sample) loadSample(sample)
  }, [sample])
  useEffect(() => {
    if (activeRun?.fresh) resultsAnchor.current?.scrollIntoView({ block: 'start', behavior: 'instant' })
  }, [activeRun])
  useEffect(() => () => submission.current?.abort(), [])
  useEffect(() => {
    if (!sessionPath) return
    const controller = new AbortController()
    setLoading(true)
    setLoadError('')
    request<{ messages: SessionMessage[] }>(sessionPath, controller.signal).then(({ messages }) => {
      if (controller.signal.aborted) return
      const problems = new Map(messages.filter((message) => message.role === 'user')
        .map(({ content }) => [content.run_id, content.problem]))
      const found = messages.filter(({ role, content }) => role === 'assistant' && content.run_id && content.audit)
        .map(({ content }) => ({ diagnosis: content as Diagnosis, problem: problems.get(content.run_id) ?? '' }))
        .reverse()
      setRuns(found)
      setSelected(found.find((item) => item.diagnosis.run_id === focusRetest)?.diagnosis.run_id ?? found[0]?.diagnosis.run_id ?? '')
      setLoading(false)
    }).catch((reason: unknown) => {
      if (controller.signal.aborted) return
      setLoadError(errorText(reason, '会话读取失败。'))
      setLoading(false)
    })
    return () => controller.abort()
  }, [sessionPath, reload, focusRetest])

  function editProblem(text: string) {
    problemImage.reset(Boolean(text.trim()))
    setProblem(text)
    setPreset((previous) => previous?.problem.trim() === text.trim() ? previous : undefined)
    setError('')
  }

  function editDerivation(text: string, index?: number) {
    derivationImage.reset(true)
    if (index === undefined) setDerivation(text)
    else setRecognizedSteps((steps) => steps?.map((step, at) => index === at ? text : step) ?? null)
    setError('')
  }

  const lines = derivation.split(/\r?\n/).filter((line) => line.trim())
  const hasDerivation = Boolean(derivation.trim() || recognizedSteps?.length)
  const imagesBusy = problemImage.busy || derivationImage.busy

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!sessionPath || submission.current || problemImage.pending() || derivationImage.pending() || loading) return
    if (!problem.trim() && !hasDerivation) return
    const controller = new AbortController()
    setError('')
    try {
      if (lines.length > 64 || (recognizedSteps?.length ?? 0) > 64) throw new Error('一次最多审计 64 行。')
      if (recognizedSteps?.some((text) => !text.trim())) throw new Error('识别步骤有空行，请补充原文或清空推导。')
      const input = {
        mode, problem, ...(preset?.case ? { case: preset.case, parameters: preset.parameters } : {}),
        ...(recognizedSteps ? { steps: recognizedSteps.map((text, index) => ({ line: index + 1, text })) }
          : format === 'numbered' ? { steps: numberedSteps(lines) } : { derivation }),
      }
      submission.current = controller
      setSubmitting(true)
      const diagnosis = await request<Diagnosis>(sessionPath + '/diagnoses', controller.signal, input)
      if (controller.signal.aborted) return
      const run = { diagnosis, problem: input.problem, fresh: true }
      setRuns((previous) => [run, ...previous.map(({ diagnosis, problem }) => ({ diagnosis, problem }))])
      setSelected(diagnosis.run_id)
      onDiagnosed()
    } catch (reason) {
      if (!controller.signal.aborted) setError(errorText(reason, '诊断请求失败。请检查连接后重试。'))
    } finally {
      if (submission.current === controller) submission.current = null
      if (!controller.signal.aborted) setSubmitting(false)
    }
  }

  return (
    <section className="panel conversation diagnosis-panel" aria-labelledby="conversation-heading">
      <div className="panel-heading diagnosis-heading">
        <h2 id="conversation-heading">错题诊断</h2>
        {runs.length > 1 && <label className="diagnosis-history"><span>诊断记录</span>
          <select value={selected} onChange={(event) => {
            setRuns((current) => current.map(({ diagnosis, problem }) => ({ diagnosis, problem })))
            setSelected(event.target.value)
          }}>
            {runs.map((run, index) => <option key={run.diagnosis.run_id} value={run.diagnosis.run_id}>
              {runs.length - index}. {run.problem ? run.problem.slice(0, 28) + (run.problem.length > 28 ? '…' : '') : '推导诊断'}
            </option>)}
          </select>
        </label>}
      </div>
      <div className="diagnosis-scroll">
        <form className={'diagnosis-composer has-beam' + (submitting || imagesBusy ? ' beam-active' : '')} onSubmit={submit}>
          <div className="diagnosis-section-head">
            <h3>题目与推导</h3>
            {samples?.length && onSample ? <select className="diagnosis-sample" aria-label="填入示例" value="" disabled={submitting || samplePending}
              onChange={(event) => {
                problemImage.reset()
                derivationImage.reset()
                onSample(event.target.value)
              }}>
              <option value="" disabled>填入示例</option>
              {samples.map(({ id, title }) => <option key={id} value={id}>{title}</option>)}
            </select> : null}
          </div>
          <ImageInput className="diagnosis-field" label="题目图片" buttonLabel="上传题目图片" disabled={modelUnavailable || submitting}
            heading={editProblemRaw ? <label htmlFor="diagnosis-problem">题目</label> : <span>题目</span>} {...problemImage.input}>
            {editProblemRaw ? <textarea id="diagnosis-problem" rows={2} maxLength={6000} value={problem} disabled={submitting}
              placeholder={modelUnavailable ? '输入题目和已知条件' : '输入题目或粘贴截图'}
              onChange={(event) => editProblem(event.target.value)} /> : (
              <div className="diagnosis-preview" tabIndex={0} aria-label="题目排版预览"><MathText text={problem} literal /></div>
            )}
            <div className="diagnosis-field-footer">
              <ImageStatus state={problemImage.state} onCancel={problemImage.reset} />
              {problem && <div className="diagnosis-edit-actions">
                <button type="button" className="diagnosis-text-button" disabled={submitting} onClick={() => {
                  problemImage.reset(true)
                  setEditProblemRaw(!editProblemRaw)
                }}>{editProblemRaw ? '完成编辑看排版' : '编辑原文本'}<span className="diagnosis-sr-only">（题目）</span></button>
                <button type="button" className="diagnosis-text-button" disabled={submitting} onClick={() => {
                  editProblem('')
                  setEditProblemRaw(true)
                }}>清空题目</button>
              </div>}
            </div>
          </ImageInput>
          <ImageInput className="diagnosis-field" label="推导照片" buttonLabel="上传推导照片" disabled={modelUnavailable || submitting}
            heading={editDerivationRaw && !recognizedSteps ? <label htmlFor="diagnosis-derivation">推导过程</label> : <span>推导过程</span>}
            {...derivationImage.input}>
            {editDerivationRaw && !recognizedSteps && <label className="diagnosis-format"><span>推导格式</span>
              <select disabled={submitting} value={format} onChange={(event) => setFormat(event.target.value === 'numbered' ? 'numbered' : 'raw')}>
                <option value="raw">按行输入</option><option value="numbered">按编号输入</option>
              </select>
            </label>}
            {recognizedSteps ? <ol className="diagnosis-preview diagnosis-preview-steps" tabIndex={editDerivationRaw ? undefined : 0}
              aria-label={editDerivationRaw ? '识别的推导步骤' : '推导排版预览'}>
              {recognizedSteps.map((step, index) => <li key={index}>
                <span className="diagnosis-step-number" aria-hidden="true">{index + 1}</span>
                {editDerivationRaw ? <textarea aria-label={'第 ' + (index + 1) + ' 步原文本'} rows={2} value={step}
                  disabled={submitting} onChange={(event) => editDerivation(event.target.value, index)} /> : <span><MathText text={step} literal /></span>}
              </li>)}
            </ol> : editDerivationRaw ? <textarea id="diagnosis-derivation" rows={3} maxLength={12000} value={derivation} disabled={submitting}
              placeholder={format === 'numbered' ? '1. 写出第一步\n2. 写出下一步' : '每行写一步，可输入 LaTeX'} onChange={(event) => editDerivation(event.target.value)} />
              : <div className="diagnosis-preview" tabIndex={0} aria-label="推导排版预览"><MathText text={derivation} literal /></div>}
            <div className="diagnosis-field-footer">
              <ImageStatus state={derivationImage.state} onCancel={derivationImage.reset} />
              {hasDerivation && <div className="diagnosis-edit-actions">
                <button type="button" className="diagnosis-text-button" disabled={submitting} onClick={() => {
                  derivationImage.reset(true)
                  setEditDerivationRaw(!editDerivationRaw)
                }}>{editDerivationRaw ? '完成编辑看排版' : '编辑原文本'}<span className="diagnosis-sr-only">（推导）</span></button>
                <button type="button" className="diagnosis-text-button" disabled={submitting} onClick={() => {
                  derivationImage.reset()
                  setRecognizedSteps(null)
                  setDerivation('')
                  setEditDerivationRaw(true)
                  setError('')
                }}>清空推导</button>
              </div>}
            </div>
          </ImageInput>
          <div className="diagnosis-actions">
            <span className="diagnosis-note">{modelUnavailable ? '配置模型后可识别图片' : modeLabels[mode]}</span>
            <button type="submit" className="diagnosis-primary" disabled={!sessionId || submitting || imagesBusy || loading || (!problem.trim() && !hasDerivation)}>
              {submitting && <ThinkingOrb size={17} busy />}{submitting ? '正在诊断…' : '提交诊断'}
            </button>
          </div>
          {error && <p role="alert" className="diagnosis-alert">{error}</p>}
        </form>
        <div ref={resultsAnchor} />
        {!sessionId && <p className="diagnosis-note">新建或选择一个学习会话后提交。</p>}
        {loading && <p role="status" className="diagnosis-note">正在读取会话…</p>}
        {loadError && <p role="alert" className="diagnosis-alert">{loadError} <button type="button" className="diagnosis-text-button" disabled={submitting} onClick={() => setReload(reload + 1)}>重试</button></p>}
        {activeRun && <RunDetails key={activeRun.diagnosis.run_id} run={activeRun} {...{ sessionPath, onSource, onLab, onFlipper, onAttempt }}
          focusVariant={focusRetest === activeRun.diagnosis.run_id} />}
      </div>
    </section>
  )
}

export function DiagnosisPanel(props: PanelProps) {
  return <DiagnosisSession key={props.sessionId ?? 'no-session'} {...props} />
}
