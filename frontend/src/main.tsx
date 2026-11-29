/// <reference types="vite/client" />
import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { DiagnosisPanel } from './DiagnosisPanel'
import { Segmented, Splitter, ThemeContext, ThinkingOrb, type Theme } from './workbench-ui'
import { notebookRequest, type Mistake } from './notebookApi'
import type { LabPreset } from './ToolsPanel'
import type { FlipperPreset } from './FlipperPanel'
import '@fontsource-variable/inter'
import '@fontsource-variable/plus-jakarta-sans'
import '@fontsource/noto-sans-sc/400.css'
import '@fontsource/jetbrains-mono/latin-400.css'
import './styles.css'

type Entry = {
  id: string
  number?: string
  title: string
  printed_page: number
  pdf_page: number
  verified: boolean
  children?: Entry[]
}

type Contents = {
  book_title: string
  page_count: number
  toc_pdf_pages: number[]
  page_spans: { pdf_start: number; pdf_end: number; offset: number }[]
  chapters: Entry[]
  back_matter: Entry[]
}

type Mode = 'multi' | 'single'
type Session = { id: string; mode: Mode; created_at: string }
type Mastery = { knowledge_id: string; mean: number; count: number }
type MasteryChip = Mastery & { title: string }
type ToolTab = 'book' | 'quantile'
type ExtensionTab = 'labs' | 'compass' | 'mastery'
type Center = 'diagnosis' | 'pitfalls' | 'notebook' | 'practice' | 'extension'
type Zoom = '85' | '100' | '118' | 'fit'

const QuantilePanel = lazy(() => import('./ToolsPanel').then((module) => ({ default: module.QuantilePanel })))
const LabsPanel = lazy(() => import('./ToolsPanel').then((module) => ({ default: module.LabsPanel })))
const MasteryPanel = lazy(() => import('./ToolsPanel').then((module) => ({ default: module.MasteryPanel })))
const PracticePanel = lazy(() => import('./PracticePanel').then((module) => ({ default: module.PracticePanel })))
const FlipperPanel = lazy(() => import('./FlipperPanel').then((module) => ({ default: module.FlipperPanel })))
const PitfallsPanel = lazy(() => import('./PitfallsPanel').then((module) => ({ default: module.PitfallsPanel })))
const NotebookPanel = lazy(() => import('./NotebookPanel').then((module) => ({ default: module.NotebookPanel })))
const CompassPanel = lazy(() => import('./CompassPanel').then((module) => ({ default: module.CompassPanel })))

const tabs: { id: ToolTab; title: string }[] = [
  { id: 'book', title: 'HIT 原书阅读器' },
  { id: 'quantile', title: '分位数计算器' },
]
const extensionTabs: { id: ExtensionTab; title: string }[] = [
  { id: 'labs', title: '概率实验室' },
  { id: 'compass', title: '统计罗盘与 CSV 体检' },
  { id: 'mastery', title: '学习诊断看板' },
]
const navigation: { id: Center; title: string; icon: string }[] = [
  { id: 'diagnosis', title: '错题诊断', icon: '✦' },
  { id: 'pitfalls', title: '易错点专题', icon: '⇄' },
  { id: 'notebook', title: '错题本', icon: '◫' },
  { id: 'practice', title: '练习与模拟卷', icon: '✎' },
  { id: 'extension', title: '拓展', icon: '◈' },
]
const appearanceTabs: { id: Theme; title: string }[] = [{ id: 'dark', title: '暗黑工艺' }, { id: 'light', title: '浅色精装' }]
const defaultLeftWidth = 248
const defaultRightWidth = 420
const workspaceKey = 'hit-probability-workbench'
const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value))

function readWorkspace(): { left?: number; right?: number; collapsed?: boolean; theme?: Theme; softLight?: boolean } {
  try { return JSON.parse(localStorage.getItem(workspaceKey) ?? '{}') ?? {} } catch { return {} }
}

type SampleTemplate = { case: string; title: string; problem: string; derivation: string; parameters?: Record<string, number | boolean | string> }
const samples: SampleTemplate[] = [
  {
    case: 'bayes_2_3_2', title: '条件概率与独立性',
    problem: '原书例 2.3.2。令 A 为患病、B 为检测阳性。患病率 0.1%，灵敏度 95%，假阳性率 0.2%。已知检测阳性，求患病的概率。',
    derivation: '0.001 * 0.95 = 0.00095\nP(A|B) = P(B|A)',
  },
  {
    case: 'ci_7_2_2', title: '样本方差与置信区间',
    problem: '原书例 7.2.2。假定胡椒粉袋重服从方差未知的正态分布。抽取 8 袋，观测为 12.1、11.9、12.4、12.3、11.9、12.1、12.4、12.1。求总体均值的 99% 双侧置信区间。',
    derivation: 'sqrt(0.04) = 0.2\n用 z 临界值构造均值置信区间',
  },
  {
    case: 'sampling_distribution', title: '分布选型与函数分布',
    problem: '袋中有 4 个红球和 6 个白球，不放回地随机抽取 3 个。记红球数为 X，求恰好抽到 2 个红球的概率。',
    derivation: '4/10 = 2/5\n取到的红球数 X 服从二项分布',
  },
  {
    case: 'normal_mean_test', title: '假设检验与功效',
    problem: '正态总体标准差为 5，抽取 25 个观测，样本均值为 12。用显著性水平 0.05 检验 H₀: μ=10 与 H₁: μ≠10，并求当 μ=12 时的功效。',
    derivation: '(12-10)/(5/sqrt(25)) = 2\n双侧拒绝域：|Z| > z_{0.05}',
  },
]
const distributionSamples: SampleTemplate[] = [
  { case: 'square_transform', title: '平方变换漏分支', problem: 'X 服从标准正态分布，令 Y=X²。求 y>0 时的分布函数，并计算 F_Y(1)。',
    derivation: 'sqrt(1)=1\nF_Y(y)=P(X≤sqrt(y))' },
  { case: 'exponential_extrema', title: '指数寿命的最小值', problem: '两个部件 X1 和 X2 独立，均服从率参数为 1 的指数分布。求两个寿命的最小值超过 1 的概率。',
    derivation: 'exp(0)=1\nP(min(X1,X2)>1)=P(X1>1或X2>1)', parameters: { n: 2 } },
]
const allSamples = [...samples, ...distributionSamples]
const sampleOptions = allSamples.map(({ case: id, title }) => ({ id, title }))
type Sample = Omit<SampleTemplate, 'title' | 'case'> & { case?: string; requestId: number }
const activeSessionKey = 'hit-probability-active-session'
const examLockNotice = '计时作答中。暂停或交卷后可切换板块并查看教材与工具。'
type Runtime = { model_available: boolean }

async function readJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options)
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  return response.json() as Promise<T>
}

function ContentsEntry({
  entry, selected, expanded, toggle, open, progress,
}: {
  entry: Entry
  selected: string | undefined
  expanded: Set<string>
  toggle: (id: string) => void
  open: (entry: Entry) => void
  progress: Record<string, MasteryChip[]>
}) {
  const isExpanded = expanded.has(entry.id)
  const label = [entry.number, entry.title].filter(Boolean).join(' ')

  return (
    <li>
      <div className="entry">
        {entry.children?.length ? (
          <button
            type="button"
            className="disclosure"
            aria-label={`${isExpanded ? '收起' : '展开'} ${label}`}
            aria-expanded={isExpanded}
            aria-controls={`children-${entry.id}`}
            onClick={() => toggle(entry.id)}
          >
            <span aria-hidden="true" />
          </button>
        ) : <span className="entry-spacer" />}
        <button
          type="button"
          className="entry-link"
          aria-label={label}
          aria-current={selected === entry.id ? 'page' : undefined}
          disabled={!entry.verified}
          onClick={() => open(entry)}
        >
          <span className="entry-text">
            <span>{entry.number && <b>{entry.number}</b>} {entry.title}</span>
            {progress[entry.id]?.map((item) => (
              <span key={item.knowledge_id} className="mastery-chip" title={item.title}>
                {item.mean.toLocaleString('zh-CN', { style: 'percent', maximumFractionDigits: 0 })} · {item.count} 次
              </span>
            ))}
          </span>
          <small>{entry.verified ? entry.printed_page : '待核对'}</small>
        </button>
      </div>
      {entry.children?.length ? (
        <ul className="entry-children" id={`children-${entry.id}`} hidden={!isExpanded}>
          {isExpanded && entry.children.map((child) => (
            <ContentsEntry key={child.id} entry={child} {...{ selected, expanded, toggle, open, progress }} />
          ))}
        </ul>
      ) : null}
    </li>
  )
}

function App() {
  const [contents, setContents] = useState<Contents | null>(null)
  const [contentsError, setContentsError] = useState(false)
  const [expanded, setExpanded] = useState(() => new Set(['chapter-2']))
  const [page, setPage] = useState(1)
  const [pageInput, setPageInput] = useState('1')
  const [selection, setSelection] = useState<Entry>()
  const [imageErrorPage, setImageErrorPage] = useState<number>()
  const [referenceTitle, setReferenceTitle] = useState<string>()
  const [workspace, setWorkspace] = useState<ToolTab>('book')
  const [extension, setExtension] = useState<ExtensionTab>('labs')
  const [openedCompass, setOpenedCompass] = useState(false)
  const [labPreset, setLabPreset] = useState<LabPreset>()
  const [samplingLab, setSamplingLab] = useState<FlipperPreset>()
  const [flipperPreset, setFlipperPreset] = useState<FlipperPreset>()
  const [focusRetest, setFocusRetest] = useState<string>()
  const [sessions, setSessions] = useState<Session[]>([])
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [preferredMode, setPreferredMode] = useState<Mode>('multi')
  const [sessionPending, setSessionPending] = useState(true)
  const [sessionError, setSessionError] = useState('')
  const [sample, setSample] = useState<Sample>()
  const [runtime, setRuntime] = useState<Runtime>()
  const [center, setCenter] = useState<Center>('diagnosis')
  const [{ locked: examLocked, paused: examPaused }, setExamState] = useState({ locked: false, paused: false })
  const [masteryRevision, setMasteryRevision] = useState(0)
  const [notebookRevision, setNotebookRevision] = useState(0)
  const [notebookCount, setNotebookCount] = useState<number>()
  const [progress, setProgress] = useState<Record<string, MasteryChip[]>>({})
  const requestId = useRef(0)
  const scanView = useRef<HTMLDivElement>(null)
  const reader = useRef<HTMLElement>(null)
  const centerView = useRef<HTMLDivElement>(null)
  const frame = useRef<HTMLElement>(null)
  const jumpTimer = useRef<ReturnType<typeof setTimeout>>(undefined)
  const [jumpNotice, setJumpNotice] = useState('')
  const [zoom, setZoom] = useState<Zoom>('100')
  const [appearance, setAppearance] = useState(readWorkspace)
  const [width, setWidth] = useState(() => window.innerWidth)
  const theme = appearance.theme === 'light' ? 'light' : 'dark'
  const collapsed = appearance.collapsed === true
  const leftMin = 180
  const rightMin = 300
  const rightMax = Math.floor(Math.max(rightMin, Math.min(720, width - (collapsed ? 0 : leftMin) - 344)))
  const rightWidth = clamp(appearance.right ?? defaultRightWidth, rightMin, rightMax)
  const leftMax = Math.floor(Math.max(leftMin, Math.min(384, width - rightWidth - 344)))
  const leftWidth = clamp(appearance.left ?? defaultLeftWidth, leftMin, leftMax)
  const mode = sessions.find((session) => session.id === sessionId)?.mode ?? preferredMode

  useLayoutEffect(() => { document.documentElement.dataset.theme = theme }, [theme])
  useEffect(() => { localStorage.setItem(workspaceKey, JSON.stringify(appearance)) }, [appearance])
  useEffect(() => {
    if (!frame.current) return
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    observer.observe(frame.current)
    return () => observer.disconnect()
  }, [])
  useEffect(() => () => clearTimeout(jumpTimer.current), [])

  useEffect(() => {
    const controller = new AbortController()
    notebookRequest<{ total: number }>('/api/mistakes', 'GET', undefined, controller.signal)
      .then(({ total }) => { if (!controller.signal.aborted) setNotebookCount(total) })
      .catch(() => {})
    return () => controller.abort()
  }, [notebookRevision])

  useEffect(() => {
    const controller = new AbortController()
    async function loadContents() {
      try {
        const response = await fetch('/api/textbook/toc', { signal: controller.signal })
        if (!response.ok) throw new Error('教材目录读取失败')
        setContents(await response.json())
      } catch {
        if (!controller.signal.aborted) setContentsError(true)
      }
    }
    void loadContents()
    return () => controller.abort()
  }, [])

  useEffect(() => {
    scanView.current?.scrollTo({ top: 0, left: 0 })
  }, [page, workspace])

  useEffect(() => {
    const controller = new AbortController()
    async function loadSessions() {
      try {
        const state = await readJson<Runtime>('/api/runtime', { signal: controller.signal }).catch(() => undefined)
        if (controller.signal.aborted) return
        setRuntime(state)
        const { sessions: existing } = await readJson<{ sessions: Session[] }>('/api/sessions', { signal: controller.signal })
        if (controller.signal.aborted) return
        const remembered = localStorage.getItem(activeSessionKey)
        setSessions(existing)
        setSessionId(existing.find((session) => session.id === remembered)?.id ?? existing[0]?.id ?? null)
      } catch {
        if (!controller.signal.aborted) setSessionError('无法读取会话，请确认后端已启动。')
      } finally {
        if (!controller.signal.aborted) setSessionPending(false)
      }
    }
    void loadSessions()
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (sessionId) localStorage.setItem(activeSessionKey, sessionId)
  }, [sessionId])

  useEffect(() => {
    const controller = new AbortController()
    async function loadMastery() {
      try {
        const { items } = await readJson<{ items: Mastery[] }>('/api/mastery', { signal: controller.signal })
        const references = await Promise.all(items.map(async (item) => {
          try {
            const reference = await readJson<{ id: string; section_id?: string; title: string; verified: boolean }>(
              `/api/textbook/items/${encodeURIComponent(item.knowledge_id)}`, { signal: controller.signal },
            )
            return reference.verified ? { item: { ...item, title: reference.title }, id: reference.section_id ?? reference.id } : null
          } catch {
            return null
          }
        }))
        if (controller.signal.aborted) return
        const index: Record<string, MasteryChip[]> = {}
        for (const row of references) if (row) (index[row.id] ??= []).push(row.item)
        setProgress(index)
      } catch {
        if (!controller.signal.aborted) setProgress({})
      }
    }
    void loadMastery()
    return () => controller.abort()
  }, [masteryRevision])

  function toggle(id: string) {
    setExpanded((previous) => {
      const next = new Set(previous)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const goToPage = useCallback((target: number, entry?: Entry) => {
    if (!contents || !Number.isInteger(target) || target < 1 || target > contents.page_count) return
    setPage(target)
    setPageInput(String(target))
    setSelection(entry)
    setReferenceTitle(undefined)
    setImageErrorPage(undefined)
    setWorkspace('book')
  }, [contents])

  function submitPage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    goToPage(Number(pageInput))
  }

  function openEntry(entry: Entry) {
    goToPage(entry.pdf_page, entry)
    showJump(entry.pdf_page, entry.title)
    showReaderOnSmallScreen()
  }

  const showJump = useCallback((target: number, title?: string) => {
    clearTimeout(jumpTimer.current)
    setJumpNotice(`已定位到 PDF 第 ${target} 页${title ? ` · ${title}` : ''}`)
    jumpTimer.current = setTimeout(() => setJumpNotice(''), 2200)
  }, [])

  const showReaderOnSmallScreen = useCallback(() => {
    if (matchMedia('(max-width: 68rem)').matches) {
      requestAnimationFrame(() => reader.current?.scrollIntoView({ block: 'start' }))
    }
  }, [])

  const openSource = useCallback((target: number, title?: string) => {
    goToPage(target)
    setReferenceTitle(title)
    showJump(target, title)
    showReaderOnSmallScreen()
  }, [goToPage, showJump, showReaderOnSmallScreen])

  const scrollToCenter = useCallback(() => {
    if (matchMedia('(max-width: 68rem)').matches) requestAnimationFrame(() => centerView.current?.scrollIntoView({ block: 'start' }))
  }, [])

  const openFlipper = useCallback((launch: Omit<FlipperPreset, 'requestId'>) => {
    setFlipperPreset({ ...launch, requestId: ++requestId.current })
    setCenter('pitfalls')
    scrollToCenter()
  }, [scrollToCenter])

  const openLab = useCallback(({ lab, params = {} }: { lab: string; params?: LabPreset['params'] }) => {
    if (lab === 'sampling') {
      setSamplingLab({ group: 'sampling', params, experiment: true, requestId: ++requestId.current })
    } else if (lab === 'bayes' || lab === 'monty-hall' || lab === 'ci-coverage' || lab === 'power' || lab === 'distribution') {
      setSamplingLab(undefined)
      setLabPreset({ lab, params, requestId: ++requestId.current })
    } else return
    setExtension('labs')
    setCenter('extension')
    scrollToCenter()
  }, [scrollToCenter])

  const refreshMastery = useCallback(() => setMasteryRevision((revision) => revision + 1), [])
  const refreshNotebook = useCallback(() => setNotebookRevision((revision) => revision + 1), [])
  const syncDiagnosis = useCallback(() => {
    void notebookRequest('/api/mistakes/sync-diagnoses', 'POST').catch(() => {}).finally(refreshNotebook)
  }, [refreshNotebook])
  const diagnosisAttempted = useCallback(() => { refreshMastery(); syncDiagnosis() }, [refreshMastery, syncDiagnosis])
  const reportExam = useCallback((locked: boolean, paused: boolean) => {
    setExamState({ locked, paused })
    if (locked) setCenter('practice')
  }, [])

  function changeSession(id: string) {
    setSample(undefined)
    setFocusRetest(undefined)
    setSessionId(id)
  }

  async function newSession(fill?: Omit<Sample, 'requestId'>) {
    if (sessionPending) return
    setSessionPending(true)
    setSessionError('')
    try {
      const created = await readJson<Session>('/api/sessions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode }),
      })
      setSessions((current) => [created, ...current])
      setSessionId(created.id)
      setFocusRetest(undefined)
      setSample(fill ? { ...fill, requestId: ++requestId.current } : undefined)
    } catch {
      setSessionError('新建会话失败，请检查本地后端后重试。')
    } finally {
      setSessionPending(false)
    }
  }

  function selectSample(fill: Omit<Sample, 'requestId'>) {
    setCenter('diagnosis')
    setFocusRetest(undefined)
    if (sessionId) setSample({ ...fill, requestId: ++requestId.current })
    else void newSession(fill)
  }

  async function openRetest(caseId: string, parameters?: NonNullable<Mistake['retest_params']>) {
    if (examLocked || sessionPending) return
    setSessionPending(true)
    setSessionError('')
    const post = (body: object) => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    try {
      let id = sessionId
      if (!id) {
        const created = await readJson<Session>('/api/sessions', post({ mode }))
        id = created.id
        setSessions((existing) => [created, ...existing])
        setSessionId(id)
      }
      const anchor = allSamples.find((entry) => entry.case === caseId)
      const created = await readJson<{ run_id: string }>(`/api/sessions/${encodeURIComponent(id)}/diagnoses`,
        post({ case: caseId, problem: parameters ? '同考点变式复测。' : anchor?.problem ?? '同考点变式复测。',
          parameters, variant_only: true }))
      setSample(undefined)
      setFocusRetest(created.run_id)
      setCenter('diagnosis')
      setWorkspace('book')
    } catch {
      setSessionError('打开复测失败，请检查后端后重试。')
    } finally {
      setSessionPending(false)
    }
  }

  async function changeMode(next: Mode) {
    setPreferredMode(next)
    if (!sessionId) return
    setSessionPending(true)
    setSessionError('')
    try {
      const updated = await readJson<Session>(`/api/sessions/${sessionId}`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: next }),
      })
      setSessions((current) => current.map((item) => item.id === updated.id ? updated : item))
    } catch {
      setSessionError('切换 Agent 模式失败，请重试。')
    } finally {
      setSessionPending(false)
    }
  }

  const span = contents?.page_spans.find((range) => page >= range.pdf_start && page <= range.pdf_end)
  const printedPage = span ? page - span.offset : undefined
  const treeProps = { selected: selection?.id, expanded, toggle, open: openEntry, progress }

  return (
    <ThemeContext.Provider value={theme}>
    <div className="app">
      <header className="masthead">
        <button className="secondary collapse-button" type="button" aria-expanded={!collapsed} aria-controls="left-pane"
          onClick={() => setAppearance((current) => ({ ...current, collapsed: !collapsed }))}>
          <span aria-hidden="true">◧</span> {collapsed ? '展开左栏' : '收起左栏'}
        </button>
        <span className="brand" aria-hidden="true">HIT</span>
        <h1>概率论学习工作台</h1>
        <div className="model-notice" role="status" title={runtime?.model_available === false ? '请填写项目根目录的 .env 并重启后端。' : undefined}>
          <ThinkingOrb muted={!runtime?.model_available} />
          <span>{runtime?.model_available ? '模型已配置' : runtime?.model_available === false ? '模型未配置 · 检查 .env' : '检查模型配置…'}</span>
        </div>
        <div className="appearance-control">
          <Segmented items={appearanceTabs} value={theme} label="显示主题" prefix="theme"
            onChange={(next) => setAppearance((current) => ({ ...current, theme: next }))} />
          <span id="theme-panel" hidden />
        </div>
      </header>

      <main ref={frame} className={`workbench${collapsed ? ' is-collapsed' : ''}`}
        style={{ '--left-width': `${leftWidth}px`, '--right-width': `${rightWidth}px` } as CSSProperties}>
        <aside id="left-pane" className="panel catalogue" aria-label="会话与教材">
          <nav className="study-nav" aria-label="学习板块">
            {navigation.map(({ id, title, icon }) => <button key={id} type="button" className="nav-item"
              aria-current={center === id ? 'page' : undefined} disabled={examLocked && id !== 'practice'}
              aria-description={id === 'practice' && examPaused ? '有一份暂停中的练习' : undefined} onClick={() => setCenter(id)}>
              <span className="nav-icon" aria-hidden="true">{icon}</span>{title}
              {id === 'notebook' && notebookCount !== undefined && <span className="nav-badge" aria-hidden="true">{notebookCount}</span>}
              {id === 'practice' && examPaused && <span className="nav-badge paused-badge" aria-hidden="true">已暂停</span>}
            </button>)}
          </nav>
          {examLocked ? <div className="panel-heading"><p>{examLockNotice}</p></div> : <>
          {center === 'diagnosis' && <section className="session-section" aria-labelledby="session-heading">
            <div className="session-title">
              <h2 id="session-heading">学习会话</h2>
              <button type="button" className="secondary" disabled={sessionPending} onClick={() => { setCenter('diagnosis'); void newSession() }}>
                新建会话
              </button>
            </div>
            <label>
              <span>当前会话</span>
              <select value={sessionId ?? ''} onChange={(event) => changeSession(event.target.value)}
                disabled={!sessions.length || sessionPending}>
                {!sessions.length && <option value="">暂无会话</option>}
                {sessions.map((session, index) => (
                  <option value={session.id} key={session.id}>
                    {sessions.length - index} · {new Date(session.created_at).toLocaleString('zh-CN', {
                      month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit',
                    })}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>编排模式</span>
              <select value={mode} disabled={sessionPending}
                onChange={(event) => void changeMode(event.target.value as Mode)}>
                <option value="multi">多 Agent</option>
                <option value="single">单 Agent</option>
              </select>
            </label>
            {sessionError && <p className="session-error" role="alert">{sessionError}</p>}
          </section>}
          <div className="catalogue-heading">
            <h2 id="catalogue-heading">HIT 教材目录</h2><span>第三版</span>
          </div>
          <nav className="contents" aria-labelledby="catalogue-heading">
            {contentsError && <p role="alert">无法加载目录。请确认后端已启动，然后刷新页面。</p>}
            {!contents && !contentsError && <p role="status">正在加载目录…</p>}
            {contents && (
              <>
                <ul className="tree">
                  {contents.chapters.map((chapter) => (
                    <ContentsEntry key={chapter.id} entry={chapter} {...treeProps} />
                  ))}
                </ul>
                <ul className="tree back-matter" aria-label="参考资料">
                  {contents.back_matter.map((entry) => (
                    <ContentsEntry key={entry.id} entry={entry} {...treeProps} />
                  ))}
                </ul>
              </>
            )}
          </nav>
          </>}
        </aside>

        <Splitter side="left" value={leftWidth} min={leftMin} max={leftMax}
          onResize={(left) => setAppearance((current) => ({ ...current, left }))}
          onReset={() => setAppearance((current) => ({ ...current, left: defaultLeftWidth }))} />
        <div className="center-area" ref={centerView}>
        <div className="center-view" hidden={center !== 'diagnosis'}>
          <DiagnosisPanel key={sessionId ?? 'no-session'} {...{ sessionId, mode, sample, focusRetest }}
            modelUnavailable={runtime?.model_available === false} onSource={openSource} onLab={openLab}
            onFlipper={openFlipper} onAttempt={diagnosisAttempted} onDiagnosed={syncDiagnosis} samples={sampleOptions} samplePending={sessionPending} onSample={(id) => {
              const selected = allSamples.find((item) => item.case === id)
              if (selected) selectSample(selected)
            }} />
        </div>
        <div className="center-view" hidden={center !== 'pitfalls'}>
          {center === 'pitfalls' && <Suspense fallback={<p className="tool-loading" role="status">正在加载易错点…</p>}>
            <PitfallsPanel preset={flipperPreset} onSource={openSource} onLab={openLab}
              onRetest={(id, params) => void openRetest(id, params)} modelUnavailable={runtime?.model_available === false}
              chapters={contents?.chapters ?? []} />
          </Suspense>}
        </div>
        <div className="center-view" hidden={center !== 'notebook'}>
          {center === 'notebook' && <Suspense fallback={<p className="tool-loading" role="status">正在加载错题本…</p>}>
            <NotebookPanel chapters={contents?.chapters.filter(({ id }) => /^chapter-[1-9]$/.test(id)) ?? []}
              modelUnavailable={runtime?.model_available === false} revision={notebookRevision} onChanged={refreshNotebook} onSource={openSource}
              onRetest={(item) => {
                if (item.retest_case) void openRetest(item.retest_case, item.retest_params ?? undefined)
                else if (item.problem.trim()) selectSample({ problem: item.problem, derivation: item.wrong_attempt })
              }} />
          </Suspense>}
        </div>
        <div className="center-view" hidden={center !== 'practice'}>
          <Suspense fallback={<section className="panel conversation panel-heading"><p role="status">正在加载练习与模拟卷…</p></section>}>
            <PracticePanel onSource={openSource} onAttempt={refreshMastery} onExamState={reportExam} onLab={openLab} visible={center === 'practice'}
              modelUnavailable={runtime?.model_available === false} notebookRevision={notebookRevision} onNotebookChanged={refreshNotebook}
              onDiagnosis={(problem, derivation, launch) => selectSample({ problem, derivation, case: launch?.case, parameters: launch?.params })} />
          </Suspense>
        </div>
        <div className="center-view" hidden={center !== 'extension'}>
          <section className="panel conversation extension-view" aria-label="拓展">
            <div className="tool-tabbar"><Segmented items={extensionTabs} value={extension} label="拓展工具" prefix="extension"
              onChange={(next) => { setExtension(next); if (next === 'compass') setOpenedCompass(true) }} /></div>
            <div className="tool-stage" id="extension-panel" role="tabpanel" aria-labelledby={`extension-${extension}`}>
              <Suspense fallback={<p className="tool-loading" role="status">正在加载拓展工具…</p>}>
                {center === 'extension' && extension === 'labs' && (samplingLab ? <>
                  <div className="panel-heading"><button type="button" className="secondary" onClick={() => setSamplingLab(undefined)}>返回实验列表</button></div>
                  <FlipperPanel preset={samplingLab} onSource={openSource} onLab={openLab} onRetest={(id, params) => void openRetest(id, params)} />
                </> : <LabsPanel preset={labPreset} />)}
                {openedCompass && <div hidden={extension !== 'compass'}><CompassPanel onSource={openSource} /></div>}
                {center === 'extension' && extension === 'mastery' && <MasteryPanel revision={masteryRevision} />}
              </Suspense>
            </div>
          </section>
        </div>
        </div>
        <Splitter side="right" value={rightWidth} min={rightMin} max={Math.max(rightMin, Math.min(rightMax, width - (collapsed ? 0 : leftWidth) - 344))}
          onResize={(right) => setAppearance((current) => ({ ...current, right }))}
          onReset={() => setAppearance((current) => ({ ...current, right: defaultRightWidth }))} />

        <section id="right-pane" className="panel reader" aria-label="原书阅读与分位数计算" ref={reader}>
          {examLocked ? <div className="panel-heading"><h2>限时作答</h2><p>{examLockNotice}</p></div> : <>
          <div className="tool-tabbar">
            <Segmented items={tabs} value={workspace} onChange={setWorkspace} label="右栏工作台" prefix="reader-tab" />
          </div>
          <div className={`tool-stage${workspace === 'book' ? ' book-stage' : ''}`} id="reader-tab-panel"
            role="tabpanel" aria-labelledby={`reader-tab-${workspace}`}>
            {workspace === 'quantile' && <Suspense fallback={<p className="tool-loading" role="status">正在加载计算器…</p>}><QuantilePanel /></Suspense>}
            {workspace === 'book' && <>
          <div className="panel-heading reader-heading">
            <div>
              <h2 id="reader-heading">原书阅读器</h2>
              <p aria-live="polite">
                {printedPage ? `印刷 P.${printedPage}` : 'PDF 原始页序'}
                {referenceTitle || selection?.title ? ` · ${referenceTitle ?? selection?.title}` : ''}
              </p>
            </div>
            {contents && (
              <button type="button" className="secondary" onClick={() => goToPage(contents.toc_pdf_pages[0])}>
                原书目录
              </button>
            )}
          </div>
          <div className="reader-stage">
          <div className="scan-view" ref={scanView}>
            {contents && (imageErrorPage === page ? (
              <p role="alert">无法加载 PDF 第 {page} 页。请确认教材文件位于项目根目录。</p>
            ) : (
              <img key={page} className={`scan${appearance.softLight ? ' soft-light' : ''}`}
                style={{ width: zoom === 'fit' ? '100%' : `${Number(zoom) * .92}%` }}
                src={`/api/textbook/pages/${page}`}
                alt={`教材 PDF 第 ${page} 页${printedPage ? `，印刷 P.${printedPage}` : ''}`}
                onError={() => setImageErrorPage(page)} />
            ))}
          </div>
          {jumpNotice && <p className="reader-jump-notice" role="status">{jumpNotice}</p>}
          <div className="reader-toolbar" aria-label="原书阅读工具">
            <button type="button" className="secondary" disabled={!contents || page === 1} onClick={() => goToPage(page - 1)}>
              <span aria-hidden="true">‹</span><span className="sr-only">上一页</span>
            </button>
            <form onSubmit={submitPage}>
              <label className="sr-only" htmlFor="pdf-page">PDF 页</label>
              <input
                id="pdf-page"
                type="number"
                min={1}
                max={contents?.page_count}
                step={1}
                value={pageInput}
                onChange={(event) => setPageInput(event.target.value)}
                disabled={!contents}
                required
              />
              <span className="page-count">/ {contents?.page_count ?? '–'}</span>
              <button type="submit" className="jump" disabled={!contents}>跳转</button>
            </form>
            <button
              type="button"
              className="secondary"
              disabled={!contents || page === contents.page_count}
              onClick={() => goToPage(page + 1)}
            >
              <span aria-hidden="true">›</span><span className="sr-only">下一页</span>
            </button>
            <div className="reader-appearance">
              <select aria-label="原书缩放" value={zoom} onChange={(event) => setZoom(event.target.value as Zoom)}>
                <option value="85">85%</option><option value="100">100%</option><option value="118">118%</option><option value="fit">适应宽度</option>
              </select>
              <button type="button" className="secondary soft-light-button" aria-pressed={appearance.softLight === true}
                onClick={() => setAppearance((current) => ({ ...current, softLight: !current.softLight }))}>护眼柔光</button>
            </div>
          </div>
          </div>
            </>}
          </div>
          </>}
        </section>
      </main>
    </div>
    </ThemeContext.Provider>
  )
}

const root = createRoot(document.getElementById('root')!)
root.render(<App />)
import.meta.hot?.dispose(() => root.unmount())
