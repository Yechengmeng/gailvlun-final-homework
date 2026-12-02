import { useCallback, useEffect, useEffectEvent, useRef, useState } from 'react'
import { HandwrittenExam } from './HandwrittenExam'
import { MathText } from './MathText'
import { PdfActions } from './PdfActions'
import { notebookRequest, type MistakeList } from './notebookApi'
import { Segmented } from './workbench-ui'
import './practice-panel.css'

type Confidence = 0.6 | 0.8 | 0.95
type Status = 'active' | 'submitted' | 'expired'
type Assessment = 'quiz' | 'exam'
type Duration = { selection: string; custom: string }
type Response = { confidence?: Confidence | null; answers: Record<string, string> }
type Responses = Record<string, Response>
type ResponseChange = Partial<Response>
type Step = { id: string; prompt: string; points: number; choices?: { value: string; label: string }[] }
type Question = { id: string; title: string; stem: string; max_points: number; steps: Step[]; kind?: 'fill' | 'choice' | 'written' }
type Reference = { id: string; title: string; number?: string; pdf_page: number; printed_page: number; verified: boolean }
type ReviewLaunch = { case?: string; lab?: string; params?: Record<string, number | boolean | string> }
type QuestionResult = {
  question_id: string; points: number; max_points: number; confidence: Confidence | null
  steps: { id: string; prompt: string; points: number; earned: number; expected: string | number | null
    answer: string | number | null; reason: string; reference?: Reference | null }[]
  review?: ReviewLaunch
}
type QuizSummary = {
  id: string; status: Status; started_at: string; deadline_at: string; submitted_at: string | null
  points: number | null; max_points: number; question_count: number
  duration_minutes?: number; untimed?: boolean; paused?: boolean; remaining_seconds?: number | null
}
type ExamResults = {
  questions: QuestionResult[]
  chapter_losses: { id: string; label: string; points: number; max_points: number; lost: number }[]
  cause_losses: { id: string; label: string; lost: number }[]
}
type TimedRecord = QuizSummary & {
  server_now: string; questions: Question[]; responses: Responses; results: QuestionResult[] | ExamResults | null
  seed?: number | null; handwritten_mode?: boolean
}
type Quiz = TimedRecord & { assessment: Assessment }
type Props = {
  onSource: (page: number) => void; onAttempt: () => void; onExamState: (locked: boolean, paused: boolean) => void
  onDiagnosis: (problem: string, derivation: string, launch?: ReviewLaunch) => void
  onLab: (launch: { lab: string; params?: ReviewLaunch['params'] }) => void
  modelUnavailable: boolean; notebookRevision: number; onNotebookChanged: () => void; visible: boolean
}

const assessmentUrl = { quiz: '/api/practice/quizzes', exam: '/api/practice/exams' }
const durations = {
  quiz: { standard: 15, min: 5, max: 120, presets: [10, 15, 30] },
  exam: { standard: 120, min: 15, max: 360, presets: [60, 90, 120] },
}
const examNotice = '按往年深圳卷题型与分值结构生成，非押题预测'
const sectionTitle = { fill: '一、填空题', choice: '二、选择题', written: '三、解答题' }
const confidences = [0.6, 0.8, 0.95] as const
const statusLabel = { active: '进行中', submitted: '已交卷', expired: '到时收卷' }
const emptyResponse: Response = { answers: {} }
const dateFormat = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'short', timeStyle: 'short' })
const percentage = new Intl.NumberFormat('zh-CN', { style: 'percent', maximumFractionDigits: 1 })

async function request<T>(url: string, method = 'GET', body?: object, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { method, signal, ...(body && {
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }) })
  if (!response.ok) {
    const detail: unknown = await response.json().then((data) => data.detail).catch(() => null)
    throw Object.assign(new Error(typeof detail === 'string' ? detail : `请求失败（${response.status}）。`), { status: response.status })
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

function timeText(seconds: number) {
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`
}

function durationText(record: QuizSummary & { assessment: Assessment }) {
  return record.untimed ? '不限时' : `${record.duration_minutes ?? durations[record.assessment].standard} 分钟`
}

function DurationFields({ kind, value, change, disabled, invalid }: {
  kind: Assessment; value: Duration; change: (value: Duration) => void; disabled: boolean; invalid: boolean
}) {
  const { min, max, presets, standard } = durations[kind]
  return <div className="practice-duration">
    <label className="practice-field practice-count">考试时长
      <select value={value.selection} disabled={disabled} onChange={(event) => change({ ...value, selection: event.target.value })}>
        {presets.map((minutes) => <option key={minutes} value={minutes}>{minutes} 分钟{minutes === standard ? '（标准）' : ''}</option>)}
        <option value="custom">自定义分钟</option>
        <option value="untimed">不限时</option>
      </select>
    </label>
    {value.selection === 'custom' && <label className="practice-field practice-count">自定义时长（分钟）
      <input type="number" inputMode="numeric" min={min} max={max} step={1} required value={value.custom}
        disabled={disabled} aria-invalid={invalid} onChange={(event) => change({ ...value, custom: event.target.value })} />
    </label>}
    {invalid && <p className="practice-error" role="status">请输入 {min}–{max} 分钟的整数。</p>}
  </div>
}

function AssessmentClock({ record, remaining, title, handwriting, busy, changeTimer, onAbort }: {
  record: Quiz; remaining: number; title: string; handwriting?: boolean; busy: boolean
  changeTimer: (paused: boolean) => void; onAbort: () => void
}) {
  const paused = record.paused === true
  const [confirmAbort, setConfirmAbort] = useState(false)
  return <header className="practice-clock" data-urgent={!paused && !record.untimed && remaining <= 60} data-paused={paused}>
    <div><h3>{title}</h3><p>闭卷手算{!handwriting && ' · 无提示'} · {durationText(record)} · {record.question_count} 题 · {record.max_points} 分</p></div>
    <div className="practice-clock-controls">
      {record.untimed ? <span className="practice-untimed">不限时练习</span> : <>
        <time role="timer" aria-label={handwriting ? '纸笔作答剩余时间' : '剩余时间'} dateTime={`PT${remaining}S`}>{timeText(remaining)}</time>
        <button type="button" className="secondary" disabled={busy || (!paused && remaining <= 0)}
          onClick={() => changeTimer(!paused)}>{paused ? '继续计时' : '暂停计时'}</button>
      </>}
      {!confirmAbort && <button type="button" className="secondary practice-abort" disabled={busy} onClick={() => setConfirmAbort(true)}>
        提前结束（不评分）
      </button>}
    </div>
    {confirmAbort && <div className="practice-abort-confirm" role="group" aria-label="确认提前结束">
      <p>本卷作答会被清除。</p>
      <button type="button" className="secondary practice-abort" disabled={busy} onClick={onAbort}>确认结束（不评分）</button>
      <button type="button" className="secondary" disabled={busy} onClick={() => setConfirmAbort(false)}>取消</button>
    </div>}
    {paused && <p className="practice-paused-note" role="status">计时已暂停。继续计时后可作答，也可直接交卷。</p>}
  </header>
}

function mergeResponses(saved: Responses, changes: Record<string, ResponseChange>): Responses {
  const merged = { ...saved }
  for (const [id, change] of Object.entries(changes)) {
    const previous = saved[id]
    merged[id] = { ...previous, ...change, answers: { ...previous?.answers, ...change.answers } }
  }
  return merged
}

function QuestionFields({ question, index, response, change }: {
  question: Question; index: number; response: Response; change: (response: ResponseChange) => void
}) {
  const confidenceRequired = !question.kind || Object.values(response.answers).some((answer) => answer.trim())
  return <article className="practice-card">
    <header className="practice-row"><h4>{index + 1}. {question.title}</h4><span>{question.max_points} 分</span></header>
    <p className="practice-stem"><MathText text={question.stem} /></p>
    {question.steps.map((step) => step.choices?.length ? <fieldset className="practice-choices" key={step.id}>
      <legend><MathText text={step.prompt} /> <small>({step.points} 分)</small></legend>
      {step.choices.map((option) => <label key={option.value}>
        <input type="radio" name={`answer-${question.id}-${step.id}`} value={option.value}
          checked={response.answers[step.id] === option.value}
          onChange={() => change({ answers: { [step.id]: option.value } })} />
        <span><MathText text={option.label} /></span>
      </label>)}
      {response.answers[step.id] && <button className="practice-source" type="button"
        onClick={() => change({ answers: { [step.id]: '' } })}>清除选择</button>}
    </fieldset> : <label className="practice-field" key={step.id}>
      <span><MathText text={step.prompt} /><small> ({step.points} 分)</small></span>
      <input type="text" value={response.answers[step.id] ?? ''} maxLength={80}
        autoComplete="off" spellCheck={false}
        onChange={(event) => change({ answers: { [step.id]: event.target.value } })} />
    </label>)}
    <fieldset className="practice-confidence">
      <legend>第 {index + 1} 题把握程度（{question.kind ? '作答后必选' : '必选'}）</legend>
      {confidences.map((confidence) => <label key={confidence}>
        <input type="radio" name={`quiz-confidence-${question.id}`} required={confidenceRequired} checked={response.confidence === confidence}
          onChange={() => change({ confidence })} />
        {percentage.format(confidence)}
      </label>)}
    </fieldset>
  </article>
}

function QuizResult({ quiz, onSource, onDiagnosis, onLab, notebookRevision, onNotebookChanged }: { quiz: Quiz } & Pick<Props,
  'onSource' | 'onDiagnosis' | 'onLab' | 'notebookRevision' | 'onNotebookChanged'>) {
  const exam = quiz.assessment === 'exam'
  const report = Array.isArray(quiz.results) ? null : quiz.results
  const questions = Array.isArray(quiz.results) ? quiz.results : report?.questions
  const [saved, setSaved] = useState<Set<string>>()
  const [changing, setChanging] = useState<string>()
  const [bookError, setBookError] = useState('')
  const [reload, setReload] = useState(0)
  const prefix = `${quiz.id}:`
  const examPath = `${assessmentUrl.exam}/${encodeURIComponent(quiz.id)}`

  useEffect(() => {
    const controller = new AbortController()
    notebookRequest<MistakeList>(`/api/mistakes?source_type=${quiz.assessment}`, 'GET', undefined, controller.signal)
      .then(({ items }) => {
        if (!controller.signal.aborted) setSaved(new Set(items.filter((item) => item.source_key?.startsWith(prefix))
          .map((item) => item.source_key!.slice(prefix.length))))
      }).catch((cause: unknown) => {
        if (!controller.signal.aborted) setBookError(cause instanceof Error ? cause.message : '读取错题本失败。')
      })
    return () => controller.abort()
  }, [quiz.assessment, prefix, notebookRevision, reload])

  async function toggle(questionId: string) {
    if (!saved || changing) return
    setChanging(questionId)
    setBookError('')
    try {
      const { included } = await notebookRequest<{ included: boolean }>('/api/mistakes/from-assessment', 'POST', {
        source_type: quiz.assessment, assessment_id: quiz.id, question_id: questionId, included: !saved.has(questionId),
      })
      setSaved((previous) => {
        const next = new Set(previous)
        if (included) next.add(questionId)
        else next.delete(questionId)
        return next
      })
      onNotebookChanged()
    } catch (cause) { setBookError(cause instanceof Error ? cause.message : '更新错题本失败。') }
    finally { setChanging(undefined) }
  }
  return <section className="practice-content" aria-label={exam ? '模拟卷成绩' : '微测成绩'}>
    <header className="practice-card practice-score" role="status">
      <h3>{statusLabel[quiz.status]}</h3>
      <p><b>{quiz.points} / {quiz.max_points}</b> 分 · {durationText(quiz)}</p>
      {exam && <><p>{examNotice}{quiz.seed == null ? '' : ` · 种子 ${quiz.seed}`}</p>
        <PdfActions url={`${examPath}/answer.pdf`} filename="hit-probability-exam-answers.pdf" label="下载 A4 参考答案 PDF" fallbackLabel="打开答案 A4 打印预览" />
        <a className="practice-source" href={`${examPath}/export`} download>导出试卷与分步解析（Markdown）</a>
      </>}
    </header>
    {bookError && <p className="practice-error" role="alert">{bookError} <button className="secondary" type="button" onClick={() => { setBookError(''); setReload(reload + 1) }}>重试读取错题本</button></p>}
    {report && <article className="practice-card">
      <h3>失分报告</h3>
      <p className="practice-note">按失分步骤归类。具体错因可进入诊断并结合推导核对。</p>
      <div className="exam-report">
        <div><h4>按章节</h4><ul>{report.chapter_losses.map((row) => <li key={row.id}>{row.label} · 得 {row.points}/{row.max_points} 分 · 失 {row.lost} 分</li>)}</ul></div>
        <div><h4>按错因</h4>{report.cause_losses.length
          ? <ul>{report.cause_losses.map((row) => <li key={row.id}>{row.label} · 失 {row.lost} 分</li>)}</ul>
          : <p>无失分</p>}</div>
      </div>
    </article>}
    {questions?.map((result, index) => {
      const question = quiz.questions.find((item) => item.id === result.question_id)
      const derivation = result.steps.map((step) => {
        const choice = question?.steps.find((item) => item.id === step.id)?.choices?.find((option) => option.value === step.answer)
        return `${step.prompt}：${choice?.label ?? (step.answer || '未作答')}`
      }).join('\n')
      const lab = result.review?.lab
      return <article className="practice-card" key={result.question_id}>
        <header className="practice-row"><h4>{index + 1}. {question?.title ?? result.question_id}</h4>
          <b>{result.points} / {result.max_points} 分</b></header>
        <button type="button" className="secondary practice-mistake-toggle" disabled={!saved || Boolean(changing)}
          aria-pressed={saved?.has(result.question_id) === true} onClick={() => void toggle(result.question_id)}>
          {changing === result.question_id ? '正在更新…' : saved?.has(result.question_id) ? '已加入错题本' : '加入错题本'}
        </button>
        <p className="practice-note">把握程度 {result.confidence == null ? '未填写' : percentage.format(result.confidence)}</p>
        {question && <p className="practice-stem"><MathText text={question.stem} /></p>}
        <ol className="practice-rubric">
          {result.steps.map((step) => {
            const choices = question?.steps.find((item) => item.id === step.id)?.choices
            const show = (value: string | number | null) => choices?.find((item) => item.value === value)?.label ?? value
            const reference = step.reference?.verified === true ? step.reference : null
            return <li key={step.id} data-full-credit={step.earned === step.points}>
              <header className="practice-row"><b><MathText text={step.prompt} /></b><strong>{step.earned} / {step.points} 分</strong></header>
              <p>作答 <MathText text={String(step.answer === '' ? '未填写' : show(step.answer) ?? '未填写')} /> · 参考 <MathText text={String(show(step.expected) ?? '—')} /></p>
              {step.reason && <p><MathText text={step.reason} /></p>}
              {reference && <button type="button" className="practice-source" onClick={() => onSource(reference.pdf_page)}>
                {reference.title}{reference.number && !reference.title.includes(reference.number) ? ` ${reference.number}` : ''} · 印刷 P.{reference.printed_page} · PDF {reference.pdf_page}
              </button>}
            </li>
          })}
        </ol>
        {exam && question && result.points < result.max_points && <div className="practice-row">
          <button type="button" className="secondary" onClick={() => onDiagnosis(question.stem, derivation, result.review)}>进入错题诊断</button>
          {lab && <button type="button" className="secondary"
            onClick={() => onLab({ lab, params: result.review?.params })}>打开对应实验</button>}
        </div>}
      </article>
    })}
  </section>
}

type ExamItem = { id: string; number: string; type: string; points: number | null; chapter_title: string | null
  section_ids: string[]; tags: string[]; method: string; difficulty: string; source_pages: number[]; verified: boolean; notes: string[] }
type Exam = { year: number; source_type: string; notes: string[]; question_count: number; declared_total: number | null
  accounted_points: number; verified: boolean; sections: { type: string; count: number; points: number | null; verified: boolean }[]; items: ExamItem[] }
type Frequency = { label: string; count: number; years: number[] }
type Blueprint = { exams: Exam[]; summary: {
  years: number[]; declared_points: number; assessed_points: number; unattributed_points: number
  question_types: { type: string; count: number; points: number }[]
  chapters: { id: string; title: string; points: number; share: number }[]
  frequent_topics: Frequency[]; quantile_patterns: Frequency[]; difference_2017: string[]; notes: string[]
} }

function FrequencyList({ items }: { items: Frequency[] }) {
  return <ul className="practice-compact-list">{items.map(({ label, count, years }) => <li key={label}>
    {label} · {count} 次{years.length > 0 && <small>（{years.join('、')}）</small>}
  </li>)}</ul>
}

function BlueprintPanel() {
  const [data, setData] = useState<Blueprint>()
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    const abort = new AbortController()
    setError('')
    request<Blueprint>('/api/practice/blueprint', 'GET', undefined, abort.signal).then(setData).catch((reason: Error) => {
      if (!abort.signal.aborted) setError(reason.message)
    })
    return () => abort.abort()
  }, [revision])
  if (!data) return error ? <div className="practice-card" role="alert">{error}<button className="secondary" onClick={() => setRevision(revision + 1)}>重试</button></div>
    : <p role="status">正在读取深圳卷蓝图…</p>
  const { summary, exams } = data
  return <section className="practice-content" aria-label="深圳卷考情蓝图">
    <article className="practice-card">
      <h3>深圳卷考情蓝图</h3>
      <p>汇总年份 {summary.years.join('、')}。卷面总分 {summary.declared_points}，可归章 {summary.assessed_points}，未归章 {summary.unattributed_points}。</p>
      {summary.notes.map((note) => <p className="practice-note" key={note}>{note}</p>)}
    </article>
    <article className="practice-card">
      <h4>题型分值</h4>
      <table className="practice-table">
        <thead><tr><th scope="col">题型</th><th scope="col">题数</th><th scope="col">分值</th></tr></thead>
        <tbody>{summary.question_types.map((item) => <tr key={item.type}>
          <th scope="row">{item.type}</th><td>{item.count}</td><td>{item.points}</td>
        </tr>)}</tbody>
      </table>
      <h4>教材各章分值</h4>
      <table className="practice-table">
        <thead><tr><th scope="col">章节</th><th scope="col">分值</th><th scope="col">占比</th></tr></thead>
        <tbody>{summary.chapters.map((row) => <tr key={row.id}>
          <th scope="row">{row.title}</th><td>{row.points}</td><td>{percentage.format(row.share)}</td>
        </tr>)}</tbody>
      </table>
    </article>
    <article className="practice-card">
      <h4>高频考点</h4><FrequencyList items={summary.frequent_topics} />
      <h4>给定分位数与手算</h4><FrequencyList items={summary.quantile_patterns} />
      <h4>2017 年卷差异</h4>{summary.difference_2017.map((item) => <p key={item}>{item}</p>)}
    </article>
    <section className="practice-card">
      <h4>六套卷结构</h4>
      {exams.map((exam) => <details key={exam.year} className="practice-exam">
        <summary>{exam.year} 年 · {exam.source_type} · {exam.question_count} 题 · {exam.verified ? '结构已核对' : '有未核对项'}</summary>
        <p>可核算 {exam.accounted_points} 分 · 卷面 {exam.declared_total ?? '待核对'} 分</p>
        {exam.notes.map((note) => <p className="practice-note" key={note}>{note}</p>)}
        <ul className="practice-compact-list">{exam.sections.map((section) => <li key={section.type}>
          {section.type} · {section.count} 题 · {section.points ?? '待核对'} 分{!section.verified && ' · 未核对'}
        </li>)}</ul>
        <ol className="practice-rubric">{exam.items.map((item) => <li key={item.id}>
          <b>{item.type} {item.number} · {item.points ?? '待核对'} 分 · {item.difficulty}</b>
          <p>{item.chapter_title ?? '待归章'}{item.section_ids.length > 0 && ` · ${item.section_ids.join('、')}`}</p>
          <p>{item.tags.join('、')}{item.method && ` · ${item.method}`}</p>
          <small>试卷 PDF 第 {item.source_pages.join('、') || '待核对'} 页 · {item.verified ? '已核对' : '待核对'}</small>
          {item.notes.map((note) => <p className="practice-note" key={note}>{note}</p>)}
        </li>)}</ol>
      </details>)}
    </section>
  </section>
}

export function PracticePanel({ onSource, onAttempt, onExamState, onDiagnosis, onLab, modelUnavailable, notebookRevision, onNotebookChanged, visible }: Props) {
  const [tab, setTab] = useState<Assessment | 'blueprint'>('quiz')
  const [history, setHistory] = useState<(QuizSummary & { assessment: Assessment })[]>([])
  const [quiz, setQuiz] = useState<Quiz>()
  const [responses, setResponses] = useState<Responses>({})
  const [questionCount, setQuestionCount] = useState<3 | 4>(4)
  const [seed, setSeed] = useState('')
  const [durationChoices, setDurationChoices] = useState<Record<Assessment, Duration>>({
    quiz: { selection: String(durations.quiz.standard), custom: String(durations.quiz.standard) },
    exam: { selection: String(durations.exam.standard), custom: String(durations.exam.standard) },
  })
  const [ready, setReady] = useState(false)
  const [revision, setRevision] = useState(0)
  const [operation, setOperation] = useState<'start' | 'open' | 'submit' | 'timeout' | 'timer' | 'abort'>()
  const [draftStatus, setDraftStatus] = useState<'saving' | 'saved' | 'error'>()
  const [error, setError] = useState('')
  const [deadline, setDeadline] = useState(0)
  const [remaining, setRemaining] = useState(0)
  const [writingMode, setWritingMode] = useState<{ id: string; enabled: boolean }>()
  const activeQuiz = useRef<Quiz>(undefined)
  const scrollPane = useRef<HTMLDivElement>(null)
  const draft = useRef<Responses>({})
  const unsaved = useRef<Responses>({})
  const draftRevision = useRef(0)
  const writes = useRef(Promise.resolve())
  const pending = useRef(false)
  const live = useRef(false)
  const expiredCheck = useRef(false)
  const hasActive = quiz?.status === 'active' || operation === 'start'
  const examLocked = (quiz?.status === 'active' && !quiz.paused && !quiz.untimed) || operation === 'start'
  const examPaused = quiz?.status === 'active' && Boolean(quiz.paused)
  const assessment = quiz?.assessment
  const timeUp = quiz?.status === 'active' && !quiz.paused && !quiz.untimed && remaining <= 0
  const assessmentTab = tab === 'blueprint' ? assessment ?? 'quiz' : tab
  const exam = assessmentTab === 'exam'
  const visibleQuiz = assessment === assessmentTab ? quiz : undefined
  const handwriting = quiz?.assessment === 'exam' && (writingMode?.id === quiz.id ? writingMode.enabled : quiz.handwritten_mode === true)
  const setHandwriting = useCallback((id: string, enabled: boolean) => setWritingMode({ id, enabled }), [])
  const records = history.filter((record) => record.assessment === assessmentTab)
  const seedNumber = Number(seed)
  const seedInvalid = seed.trim() !== '' && (!/^\d+$/.test(seed.trim()) || !Number.isSafeInteger(seedNumber))
  const kind = exam ? 'exam' : 'quiz'
  const duration = durationChoices[kind]
  const untimed = duration.selection === 'untimed'
  const minutesText = duration.selection === 'custom' ? duration.custom : duration.selection
  const minutes = untimed ? durations[kind].standard : Number(minutesText)
  const durationInvalid = !untimed && (!/^\d+$/.test(minutesText) || minutes < durations[kind].min || minutes > durations[kind].max)
  const durationFields = <DurationFields kind={kind} value={duration} disabled={Boolean(operation)} invalid={durationInvalid}
    change={(value) => setDurationChoices((previous) => ({ ...previous, [kind]: value }))} />

  useEffect(() => { if (ready) onExamState(examLocked, examPaused) }, [ready, examLocked, examPaused, onExamState])
  useEffect(() => { if (visible && examPaused && assessment) setTab(assessment) }, [visible, examPaused, assessment])
  useEffect(() => { scrollPane.current?.scrollTo({ top: 0 }) }, [tab, quiz?.id, quiz?.status])

  function showQuiz(result: Quiz, preserveDraft = false) {
    const finishedActive = activeQuiz.current?.id === result.id && activeQuiz.current.status === 'active' && result.status !== 'active'
    const queued = preserveDraft && result.status === 'active' && activeQuiz.current?.id === result.id ? unsaved.current : {}
    const answers = mergeResponses(result.responses, queued)
    activeQuiz.current = result
    draft.current = answers
    unsaved.current = queued
    draftRevision.current += 1
    expiredCheck.current = false
    const duration = result.untimed ? 0 : result.paused ? (result.remaining_seconds ?? 0) * 1000
      : Math.max(0, Date.parse(result.deadline_at) - Date.parse(result.server_now))
    setQuiz(result)
    setResponses(answers)
    setDeadline(performance.now() + duration)
    setRemaining(Math.ceil(duration / 1000))
    setHistory((list) => [result, ...list.filter((item) => item.id !== result.id)].sort((a, b) => b.started_at.localeCompare(a.started_at)))
    setDraftStatus(Object.keys(queued).length ? 'error' : undefined)
    if (result.status === 'active') setTab(result.assessment)
    if (finishedActive) onAttempt()
  }

  const initialize = useEffectEvent(async (signal: AbortSignal) => {
    try {
      setError('')
      const [{ quizzes }, { exams }] = await Promise.all([
        request<{ quizzes: QuizSummary[] }>(assessmentUrl.quiz, 'GET', undefined, signal),
        request<{ exams: QuizSummary[] }>(assessmentUrl.exam, 'GET', undefined, signal),
      ])
      if (signal.aborted) return
      const records = [
        ...exams.map((record) => ({ ...record, assessment: 'exam' as const })),
        ...quizzes.map((record) => ({ ...record, assessment: 'quiz' as const })),
      ].sort((a, b) => b.started_at.localeCompare(a.started_at))
      setHistory(records)
      const active = records.find((record) => record.status === 'active')
      if (active) {
        const result = await request<TimedRecord>(`${assessmentUrl[active.assessment]}/${encodeURIComponent(active.id)}`, 'GET', undefined, signal)
        if (!signal.aborted) {
          showQuiz({ ...result, assessment: active.assessment })
          if (result.status !== 'active') onAttempt()
        }
      } else if (records.some((record) => record.status === 'expired')) {
        onAttempt()
      }
      if (!signal.aborted) setReady(true)
    } catch (reason) {
      if (!signal.aborted) setError((reason as Error).message)
    }
  })

  useEffect(() => {
    const abort = new AbortController()
    live.current = true
    void initialize(abort.signal)
    return () => { live.current = false; abort.abort() }
  }, [revision])

  useEffect(() => {
    if (quiz?.status !== 'active' || quiz.paused || quiz.untimed) return
    const timer = window.setInterval(() => {
      if (!activeQuiz.current?.paused) setRemaining(Math.ceil(Math.max(0, deadline - performance.now()) / 1000))
    }, 250)
    return () => window.clearInterval(timer)
  }, [quiz?.status, quiz?.paused, quiz?.untimed, deadline])

  function persist() {
    if (!activeQuiz.current || activeQuiz.current.paused) return
    const { id } = activeQuiz.current
    const version = ++draftRevision.current
    setDraftStatus('saving')
    writes.current = writes.current.then(async () => {
      const current = activeQuiz.current
      if (!live.current || version !== draftRevision.current || current?.id !== id || current.status !== 'active' || current.paused) return
      const changes = unsaved.current
      unsaved.current = {}
      const url = `${assessmentUrl[current.assessment]}/${encodeURIComponent(id)}`
      try {
        const result = await request<TimedRecord>(url, 'PATCH', { responses: changes })
        if (!live.current || activeQuiz.current?.id !== id) return
        if (result.status !== 'active') showQuiz({ ...result, assessment: current.assessment })
        else if (version === draftRevision.current) setDraftStatus('saved')
      } catch (reason) {
        if (!live.current || activeQuiz.current?.id !== id) return
        unsaved.current = mergeResponses(changes, unsaved.current)
        if (version === draftRevision.current) setDraftStatus('error')
        if (reason instanceof Error && 'status' in reason && reason.status === 409) {
          const result = await request<TimedRecord>(url).catch(() => undefined)
          if (live.current && activeQuiz.current?.id === id && result?.paused) showQuiz({ ...result, assessment: current.assessment }, true)
        }
      }
    })
  }

  function change(questionId: string, response: ResponseChange) {
    if (pending.current || activeQuiz.current?.status !== 'active' || activeQuiz.current.paused) return
    const updates = { [questionId]: response }
    const next = mergeResponses(draft.current, updates)
    draft.current = next
    unsaved.current = mergeResponses(unsaved.current, updates)
    setResponses(next)
    persist()
  }

  async function open(id?: string, random = false) {
    if (pending.current || hasActive || tab === 'blueprint' || (!id && durationInvalid)) return
    pending.current = true
    setOperation(id ? 'open' : 'start')
    setError('')
    try {
      const url = assessmentUrl[tab]
      const body = { ...(tab === 'quiz' ? { count: questionCount } : seed.trim() && !random ? { seed: seedNumber } : {}),
        ...(untimed ? { untimed: true } : { duration_minutes: minutes }) }
      const result = id ? await request<TimedRecord>(`${url}/${encodeURIComponent(id)}`)
        : await request<TimedRecord>(url, 'POST', body)
      if (live.current) showQuiz({ ...result, assessment: tab })
    } catch (reason) {
      if (live.current) setError((reason as Error).message)
    } finally {
      pending.current = false
      if (live.current) setOperation(undefined)
    }
  }

  async function changeTimer(paused: boolean) {
    const current = activeQuiz.current
    if (pending.current || current?.status !== 'active' || current.untimed) return
    pending.current = true
    setOperation('timer')
    setError('')
    const url = `${assessmentUrl[current.assessment]}/${encodeURIComponent(current.id)}`
    function stillActive() {
      return live.current && activeQuiz.current?.id === current?.id && activeQuiz.current?.status === 'active'
    }
    try {
      await writes.current
      if (!stillActive()) return
      const result = await request<TimedRecord>(`${url}/${paused ? 'pause' : 'resume'}`, 'POST')
      if (!stillActive()) return
      showQuiz({ ...result, assessment: current.assessment }, true)
      if (!result.paused && result.status === 'active' && Object.keys(unsaved.current).length) persist()
    } catch (reason) {
      if (!stillActive()) return
      const latest = await request<TimedRecord>(url).catch(() => undefined)
      if (!stillActive()) return
      if (latest) showQuiz({ ...latest, assessment: current.assessment }, true)
      setError((reason as Error).message)
    } finally {
      pending.current = false
      if (live.current) setOperation(undefined)
    }
  }

  async function finish(afterDeadline: boolean) {
    if (pending.current || activeQuiz.current?.status !== 'active') return
    pending.current = true
    setOperation(afterDeadline ? 'timeout' : 'submit')
    setError('')
    try {
      await writes.current
      if (!live.current || activeQuiz.current?.status !== 'active') return
      const { id, assessment } = activeQuiz.current
      const url = `${assessmentUrl[assessment]}/${encodeURIComponent(id)}`
      const result = afterDeadline ? await request<TimedRecord>(url) : await request<TimedRecord>(`${url}/submit`, 'POST', { responses: unsaved.current })
      if (live.current) showQuiz({ ...result, assessment })
    } catch (reason) {
      if (live.current) setError((reason as Error).message)
    } finally {
      pending.current = false
      if (live.current) setOperation(undefined)
    }
  }

  async function abort() {
    const current = activeQuiz.current
    if (pending.current || current?.status !== 'active') return
    pending.current = true
    setOperation('abort')
    setError('')
    const { id, assessment } = current
    const url = `${assessmentUrl[assessment]}/${encodeURIComponent(id)}`
    const stillActive = () => live.current && activeQuiz.current?.id === id && activeQuiz.current.status === 'active'

    function clearAssessment() {
      activeQuiz.current = undefined
      draft.current = {}
      unsaved.current = {}
      draftRevision.current += 1
      setQuiz(undefined)
      setResponses({})
      setDraftStatus(undefined)
      setWritingMode(undefined)
      setRemaining(0)
      setHistory((list) => list.filter((record) => record.id !== id))
    }

    try {
      await writes.current
      if (!stillActive()) return
      await request<void>(`${url}/abort`, 'POST')
      if (stillActive()) clearAssessment()
    } catch (reason) {
      if (!stillActive()) return
      if (reason instanceof Error && 'status' in reason && (reason.status === 404 || reason.status === 409)) {
        try {
          const latest = await request<TimedRecord>(url)
          if (stillActive() && latest.status !== 'active') showQuiz({ ...latest, assessment })
        } catch (readError) {
          if (stillActive() && readError instanceof Error && 'status' in readError && readError.status === 404) {
            clearAssessment()
            return
          }
        }
      }
      if (live.current) setError((reason as Error).message)
    } finally {
      pending.current = false
      if (live.current) setOperation(undefined)
    }
  }

  const checkDeadline = useEffectEvent(() => {
    if (expiredCheck.current || pending.current) return
    expiredCheck.current = true
    void finish(true)
  })
  useEffect(() => { if (timeUp && !operation && !handwriting) checkDeadline() }, [timeUp, operation, handwriting])

  return <section className="panel conversation practice-panel" aria-label="练习板块">
    <div className="practice-switch"><Segmented items={[
      { id: 'quiz', title: '15 分钟靶向微测', disabled: Boolean(operation) || (hasActive && assessment !== 'quiz') },
      { id: 'exam', title: '70 分深圳模拟卷', disabled: Boolean(operation) || (hasActive && assessment !== 'exam') },
      { id: 'blueprint', title: '深圳卷考情蓝图', disabled: !ready || examLocked },
    ]} value={tab} onChange={setTab} label="练习板块视图" prefix="practice-tab" /></div>
    <div className="practice-scroll" ref={scrollPane} id="practice-tab-panel" role="tabpanel" aria-labelledby={`practice-tab-${tab}`}>
      {tab === 'blueprint' && <BlueprintPanel />}
      <div className="practice-content" hidden={tab === 'blueprint'}>
        {error && <p className="practice-error" role="alert">{error}</p>}
        {!ready && (error ? <button type="button" className="secondary" onClick={() => setRevision(revision + 1)}>重试读取练习记录</button>
          : <p role="status">正在读取练习记录…</p>)}
        {ready && !hasActive && (exam ? <article className="practice-card exam-start">
          <h3>深圳卷手算模拟</h3>
          <p>{examNotice}。</p>
          <p>70 分 · 闭卷手算。5 道填空、5 道选择、7 道解答。选限时后，生成即开始计时。</p>
          <form className="practice-row" onSubmit={(event) => { event.preventDefault(); void open() }}>
            {durationFields}
            <label className="practice-field practice-count">试卷种子（可选）
              <input type="text" inputMode="numeric" maxLength={16} value={seed}
                placeholder="留空随机生成" onChange={(event) => setSeed(event.target.value)} />
            </label>
            <button type="submit" className="jump" disabled={Boolean(operation) || seedInvalid || durationInvalid}>生成并开始</button>
            {records.length > 0 && <button type="button" className="secondary" disabled={Boolean(operation) || durationInvalid}
              onClick={() => { setSeed(''); void open(undefined, true) }}>换一套卷</button>}
          </form>
          {seedInvalid && <p className="practice-error">请输入 0–9007199254740991 之间的整数。</p>}
        </article> : <article className="practice-card">
          <h3>靶向微测</h3>
          <p>优先从复习队列抽题。闭卷手算，每题需填写把握程度，交卷后查看采分点和教材依据。</p>
          {durationFields}
          <div className="practice-row">
            <label className="practice-field practice-count">题数
              <select value={questionCount} disabled={Boolean(operation)} onChange={(event) => setQuestionCount(event.target.value === '3' ? 3 : 4)}>
                <option value="3">3 题</option><option value="4">4 题</option>
              </select>
            </label>
            <button type="button" className="jump" disabled={Boolean(operation) || durationInvalid} onClick={() => void open()}>
              {untimed ? '开始不限时微测' : durationInvalid ? '开始微测' : `开始 ${minutes} 分钟微测`}
            </button>
          </div>
        </article>)}
        {exam && visibleQuiz && <>
          <section className="practice-card" aria-label="A4 模拟卷">
            <h3>试卷 PDF</h3>
            <PdfActions url={`${assessmentUrl.exam}/${encodeURIComponent(visibleQuiz.id)}/paper.pdf`} filename="hit-probability-exam-paper.pdf"
              label="下载 A4 模拟卷 PDF" fallbackLabel="打开试卷 A4 打印预览" />
          </section>
          {handwriting && visibleQuiz.status === 'active' && <AssessmentClock record={visibleQuiz} remaining={remaining}
            title="纸笔作答" handwriting busy={Boolean(operation)} changeTimer={(paused) => void changeTimer(paused)} onAbort={() => void abort()} />}
          <HandwrittenExam<TimedRecord> key={visibleQuiz.id} examId={visibleQuiz.id} status={visibleQuiz.status} questions={visibleQuiz.questions}
            modelUnavailable={modelUnavailable} timeUp={timeUp} paused={visibleQuiz.paused === true} timerBusy={operation === 'timer' || operation === 'abort'}
            duration={durationText(visibleQuiz)} onMode={setHandwriting} onGraded={(result) => {
              const regrade = activeQuiz.current?.status === 'submitted'
              showQuiz({ ...result, assessment: 'exam' })
              if (regrade) onAttempt()
              onNotebookChanged()
            }} />
        </>}
        {visibleQuiz?.status === 'active' && !handwriting && <form className="practice-content" onSubmit={(event) => { event.preventDefault(); void finish(false) }}>
          <AssessmentClock record={visibleQuiz} remaining={remaining} title={exam ? '模拟卷进行中' : '微测进行中'}
            busy={Boolean(operation)} changeTimer={(paused) => void changeTimer(paused)} onAbort={() => void abort()} />
          {exam && <p className="practice-note">{examNotice}。</p>}
          <fieldset className="practice-question-group" disabled={Boolean(operation) || timeUp || visibleQuiz.paused}>
            <legend className="practice-hidden">{exam ? '模拟试题' : '微测试题'}</legend>
            {visibleQuiz.questions.map((question, index) => <div className="exam-question" key={question.id}>
              {question.kind && question.kind !== visibleQuiz.questions[index - 1]?.kind && <h3 className="exam-section">{sectionTitle[question.kind]}</h3>}
              <QuestionFields question={question} index={index}
                response={responses[question.id] ?? emptyResponse} change={(value) => change(question.id, value)} />
            </div>)}
          </fieldset>
          <footer className="practice-card">
            {timeUp ? <div className="practice-row"><p role="status">时间到，按服务器已保存草稿收卷。</p>
              <button type="button" className="secondary" disabled={Boolean(operation)} onClick={() => void finish(true)}>同步到时成绩</button></div>
              : <div className="practice-row"><button type="submit" className="jump" disabled={Boolean(operation)}>交卷并判分</button>
                <p className="practice-note" role="status">{draftStatus === 'saving' ? '保存草稿中…' : draftStatus === 'saved' ? '草稿已保存' : draftStatus === 'error' ? '草稿尚未保存' : ''}</p>
                {draftStatus === 'error' && !visibleQuiz.paused && <button type="button" className="secondary" disabled={Boolean(operation)}
                  onClick={persist}>重试保存</button>}
              </div>}
          </footer>
        </form>}
        {visibleQuiz && visibleQuiz.status !== 'active' && <QuizResult key={visibleQuiz.id} quiz={visibleQuiz}
          {...{ onSource, onDiagnosis, onLab, notebookRevision, onNotebookChanged }} />}
        {ready && !hasActive && <section className="practice-card" aria-label={exam ? '模拟卷历史' : '微测历史'}>
          <h3>{exam ? '模拟卷历史' : '微测历史'}</h3>
          {records.length ? <ul className="practice-history">{records.map((record) => <li key={record.id}>
            <button type="button" className="secondary practice-history-button" disabled={Boolean(operation)}
              aria-current={record.id === visibleQuiz?.id ? 'true' : undefined} onClick={() => void open(record.id)}>
              {dateFormat.format(new Date(record.started_at))} · {statusLabel[record.status]} · {durationText(record)}
              <span>{record.points == null ? `${record.question_count} 题` : `${record.points} / ${record.max_points} 分`}</span>
            </button>
          </li>)}</ul> : <p className="practice-note">{exam ? '暂无模拟卷记录。' : '暂无微测记录。'}</p>}
        </section>}
      </div>
    </div>
  </section>
}
