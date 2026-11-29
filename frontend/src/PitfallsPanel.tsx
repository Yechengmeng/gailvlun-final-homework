import { useEffect, useRef, useState } from 'react'
import type { ComponentProps, FormEvent } from 'react'
import { ChapterPicker, chapterNotice, useChapterChoice } from './ChapterPicker'
import { FlipperPanel } from './FlipperPanel'
import { ImageInput } from './ImageInput'
import { MathText } from './MathText'
import { Segmented, ThinkingOrb } from './workbench-ui'
import './pitfalls-panel.css'

type Chapter = { id: string; title: string; number?: string | number }
type Props = ComponentProps<typeof FlipperPanel> & { chapters: Chapter[]; modelUnavailable: boolean }
type Tab = 'flip' | 'highfreq' | 'mine'
type Source = { title: string; printedPage: number; pdfPage: number; verified: true }
type Explanation = { title: string; wrong_example: string; right_method: string; reminder: string }
type Builtin = Explanation & { id: string; chapterIds: string[]; chapterLabel: string; sources: Source[] }
type NoteDraft = Explanation & { chapter_id: string | null; pdf_page: number | null }
type Note = NoteDraft & { id: number; chapter_auto?: boolean }

const builtins: Builtin[] = [
  {
    id: 'mutual-independence', chapterIds: ['chapter-1', 'chapter-2'], chapterLabel: '第 1–2 章',
    title: '互斥与相互独立',
    wrong_example: '“两个事件不能同时发生，所以它们互相独立。”',
    right_method: String.raw`互斥给出 $A\cap B=\varnothing$，独立要检验 $P(A\cap B)=P(A)P(B)$。两事件概率都大于零时，互斥使等式左边为零、右边为正。`,
    reminder: '若其中一个事件的概率为零，乘积判据仍成立。用条件概率判断时，先确认条件事件的概率为正。',
    sources: [
      { title: '1.2 互不相容事件', printedPage: 8, pdfPage: 20, verified: true },
      { title: '定义 2.4.1 事件独立性', printedPage: 35, pdfPage: 47, verified: true },
    ],
  },
  {
    id: 'correlation-independence', chapterIds: ['chapter-4', 'chapter-5'], chapterLabel: '第 4–5 章',
    title: '不相关与相互独立',
    wrong_example: String.raw`“算出 $\rho=0$，就可以把联合分布拆成边缘分布的乘积。”`,
    right_method: String.raw`相关系数存在时，独立可推出不相关。反向一般不成立。取 $X\sim N(0,1)$、$Y=X^2$，奇次矩为零，所以 $\operatorname{Cov}(X,Y)=0$，但 $Y$ 由 $X$ 决定。`,
    reminder: '题设给出联合二维正态且两边方差为正时，零相关和独立等价。仅给出两个边缘都服从正态，仍需核对联合分布。',
    sources: [
      { title: '例 5.3.1 零相关反例', printedPage: 132, pdfPage: 144, verified: true },
      { title: '式 (5.36) 及例 5.3.4', printedPage: 134, pdfPage: 146, verified: true },
    ],
  },
  {
    id: 'function-support', chapterIds: ['chapter-3', 'chapter-4'], chapterLabel: '第 3–4 章',
    title: '平方变换与卷积的取值范围',
    wrong_example: String.raw`“求 $X^2$ 的密度只取正根。做卷积时，只按 $X$ 的取值区间积分。”`,
    right_method: String.raw`平方变换先写 $X^2\le y\iff -\sqrt y\le X\le\sqrt y$（$y\ge0$），只计入 $X$ 取值范围内的分支。独立且有密度时，$Z=X+Y$ 用 $\int f_X(x)f_Y(z-x)\,dx$。$x$ 与 $z-x$ 要分别落在 $X$ 与 $Y$ 的取值范围内。`,
    reminder: String.raw`平方换元时，每个有效分支用原密度乘反解函数导数的绝对值，再将结果相加。卷积先求两个取值约束的交集，随 $z$ 改变上下限，交集为空时密度为零。`,
    sources: [
      { title: '例 3.6.3 正态变量的平方', printedPage: 71, pdfPage: 83, verified: true },
      { title: '式 (4.31) 与例 4.5.3 卷积', printedPage: 96, pdfPage: 108, verified: true },
    ],
  },
  {
    id: 'chebyshev-exponential', chapterIds: ['chapter-3', 'chapter-5'], chapterLabel: '第 3、5 章',
    title: '切比雪夫界与指数分布的均值参数',
    wrong_example: String.raw`“把教材的 $\lambda$ 直接当均值，再把切比雪夫式右边当作实际尾概率。”`,
    right_method: String.raw`切比雪夫给 $P(|X-E(X)|\ge\varepsilon)\le D(X)/\varepsilon^2$（$\varepsilon>0$）。教材 $E(\lambda)$ 用速率 $\lambda$，均值为 $1/\lambda$，方差为 $1/\lambda^2$。若题目给的是均值 $b$，则 $\lambda=1/b$、$D(X)=b^2$。`,
    reminder: String.raw`只知均值和方差时可用切比雪夫给界。若已知是指数分布并要求精确概率，按所求区间用分布函数或尾概率计算，例如 $P(X>t)=e^{-t/b}$（$t\ge0$）。`,
    sources: [
      { title: '定理 5.4.1 切比雪夫不等式', printedPage: 136, pdfPage: 148, verified: true },
      { title: '表 5.1 指数分布参数', printedPage: 129, pdfPage: 141, verified: true },
      { title: '式 (3.28) 指数分布函数', printedPage: 63, pdfPage: 75, verified: true },
    ],
  },
  {
    id: 'variance-endpoint-mle', chapterIds: ['chapter-6', 'chapter-7'], chapterLabel: '第 6–7 章',
    title: '无偏方差与最大似然估计',
    wrong_example: String.raw`“估计总体方差，分母一律用 $n-1$；均匀分布的似然也要令导数为零。”`,
    right_method: String.raw`独立同分布且方差有限时，$S^2=\sum_i(X_i-\bar X)^2/(n-1)$ 是无偏估计（$n\ge2$）。对均值未知的正态样本，方差的最大似然估计是 $\sum_i(X_i-\bar X)^2/n$（离差平方和为正时）。`,
    reminder: String.raw`若密度在 $(0,\theta]$ 上取 $1/\theta$，正样本的似然只在 $\theta\ge x_{(n)}$ 时非零，且在该区间递减。所以 $\hat\theta=\max_i X_i$。先写参数可行域，再找极值。`,
    sources: [
      { title: '式 (6.9) 样本方差', printedPage: 163, pdfPage: 175, verified: true },
      { title: '例 7.1.14 方差无偏性', printedPage: 182, pdfPage: 194, verified: true },
      { title: '例 7.1.7–8 正态与均匀分布的最大似然估计', printedPage: 178, pdfPage: 190, verified: true },
    ],
  },
]

const emptyNote: NoteDraft = { title: '', chapter_id: null, wrong_example: '', right_method: '', reminder: '', pdf_page: null }
const explanationFields = [
  ['wrong_example', '典型错法'], ['right_method', '正确做法'], ['reminder', '检查提醒'],
] as const

async function pitfallsRequest<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options)
  if (response.status === 204) return undefined as T
  const data = await response.json().catch(() => null)
  if (!response.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : '请求失败（' + response.status + '）。')
  return data as T
}

function jsonRequest(method: string, body: unknown): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

function matches(note: Explanation, query: string) {
  return [note.title, note.wrong_example, note.right_method, note.reminder].some((value) => value.toLocaleLowerCase().includes(query))
}

function chapterName(chapter: Chapter) {
  return [chapter.number, chapter.title].filter((item) => item !== undefined && item !== '').join(' · ')
}

function PitfallContents({ note, literal }: { note: Explanation; literal?: boolean }) {
  return <dl className="pitfall-explanation">
    {explanationFields.map(([key, label]) => note[key] && <div key={key} className={'pitfall-copy pitfall-copy-' + key}>
      <dt>{label}</dt>
      <dd><MathText text={note[key]} literal={literal} /></dd>
    </div>)}
  </dl>
}

function PitfallEditor({ initial, chapters, modelUnavailable, busy, onSave, onCancel }: {
  initial: NoteDraft; chapters: Chapter[]; modelUnavailable: boolean; busy: boolean
  onSave: (draft: NoteDraft & { auto_classify: boolean }) => Promise<void>; onCancel: () => void
}) {
  const [draft, setDraft] = useState<NoteDraft>(initial)
  const chapterChoice = useChapterChoice(chapters, initial.chapter_id, 'id' in initial)
  const [page, setPage] = useState(initial.pdf_page?.toString() ?? '')
  const [imageReading, setImageReading] = useState(false)
  const [recognizing, setRecognizing] = useState(false)
  const [ocrStatus, setOcrStatus] = useState('')
  const [editingText, setEditingText] = useState(true)
  const [error, setError] = useState('')
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])

  function stopRecognition() {
    request.current?.abort()
    request.current = null
    setRecognizing(false)
  }

  async function recognize(payload: { image_data_url: string }, name: string) {
    stopRecognition()
    const controller = new AbortController()
    request.current = controller
    setRecognizing(true)
    setError('')
    setOcrStatus('正在识别 ' + name + '…')
    try {
      type OcrFields = Pick<NoteDraft, 'title' | 'chapter_id' | 'wrong_example' | 'right_method' | 'reminder'> & { chapter_auto?: boolean }
      const fields = await pitfallsRequest<OcrFields>('/api/tools/ocr-pitfall', {
        ...jsonRequest('POST', payload), signal: controller.signal,
      })
      if (controller.signal.aborted) return
      setDraft((current) => ({
        ...current,
        title: fields.title || current.title,
        wrong_example: fields.wrong_example || current.wrong_example,
        right_method: fields.right_method || current.right_method,
        reminder: fields.reminder || current.reminder,
      }))
      chapterChoice.fromImage(fields.chapter_id, fields.chapter_auto)
      setEditingText(false)
      setOcrStatus('已填入识别结果。请核对文字和公式，再保存。')
    } catch (cause) {
      if (controller.signal.aborted) return
      setOcrStatus('')
      setError(cause instanceof Error ? cause.message : '图片识别失败。')
    } finally {
      if (!controller.signal.aborted) setRecognizing(false)
    }
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || recognizing || imageReading || chapterChoice.pending) return
    if (!draft.title.trim()) {
      setEditingText(true)
      setError('请填写标题。')
      return
    }
    setError('')
    try {
      await onSave({
        title: draft.title.trim(),
        ...chapterChoice.request,
        wrong_example: draft.wrong_example.trim(),
        right_method: draft.right_method.trim(),
        reminder: draft.reminder.trim(),
        pdf_page: page === '' ? null : Number(page),
      })
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '保存失败。')
    }
  }

  const hasPreview = explanationFields.some(([key]) => draft[key].trim())
  return <form className={`pitfall-editor has-beam${imageReading || recognizing ? ' beam-active' : ''}`} onSubmit={save} aria-label="个人易错点编辑器">
    <header>
      <h3>{'id' in initial ? '编辑易错点' : '新增易错点'}</h3>
      <button className="secondary" type="button" onClick={onCancel} disabled={busy}>取消</button>
    </header>
    <ImageInput label="易错点照片，可上传、拖放或粘贴" buttonLabel="上传或拍照"
      disabled={modelUnavailable || busy || recognizing || chapterChoice.pending} onImage={recognize} onReading={setImageReading}
      onError={(message) => { setError(message); setOcrStatus('') }} className="pitfall-upload">
      {modelUnavailable && <span>图片识别需要模型配置，可直接填写下方内容。</span>}
    </ImageInput>
    {(imageReading || ocrStatus) && <p className="pitfall-note pitfall-ocr-state" role="status">
      {(imageReading || recognizing) && <ThinkingOrb busy />}{imageReading ? '正在读取图片…' : ocrStatus}
    </p>}
    {recognizing && <button type="button" className="secondary pitfall-stop" onClick={() => {
      stopRecognition()
      setOcrStatus('已停止图片识别。')
    }}>停止识别</button>}
    <fieldset disabled={recognizing || imageReading || busy || chapterChoice.pending}>
      {editingText ? <label>标题<input required value={draft.title}
        onChange={(event) => setDraft({ ...draft, title: event.target.value })} /></label>
        : <p><strong><MathText text={draft.title || '待填写标题'} literal /></strong></p>}
      <div className="pitfall-editor-meta">
        <ChapterPicker choice={chapterChoice} title={draft.title} text={[draft.wrong_example, draft.right_method, draft.reminder].join('\n')} />
        <label>个人参考 PDF 页（可选）<input value={page} type="number" min={1} max={306} step={1}
          onChange={(event) => setPage(event.target.value)} /></label>
      </div>
      {editingText && explanationFields.map(([key, label]) => <label key={key}>{label}
        <textarea rows={2} value={draft[key]} onChange={(event) => setDraft({ ...draft, [key]: event.target.value })} />
      </label>)}
    </fieldset>
    {editingText && <p className="pitfall-note">公式可用 $…$ 或 $$…$$ 输入。</p>}
    {(hasPreview || !editingText) && <button className="secondary" type="button" disabled={recognizing || busy}
      onClick={() => setEditingText((current) => !current)}>{editingText ? '完成编辑看排版' : '编辑原文本'}</button>}
    {!editingText && hasPreview && <div className="pitfall-preview" aria-label="易错点排版预览">
      <PitfallContents note={draft} literal />
    </div>}
    {error && <p className="pitfall-error" role="alert">{error}</p>}
    <button className="jump" type="submit" disabled={busy || imageReading || recognizing || chapterChoice.pending}>{busy ? '正在保存…' : '保存易错点'}</button>
  </form>
}

export function PitfallsPanel({ preset, onSource, onLab, onRetest, modelUnavailable, chapters }: Props) {
  const presetId = preset?.requestId
  const [selection, setSelection] = useState<{ presetId: number | undefined; tab: Tab }>({ presetId, tab: 'flip' })
  const [items, setItems] = useState<Note[]>([])
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState('')
  const [loadId, setLoadId] = useState(0)
  const [mutation, setMutation] = useState<'save' | 'delete' | null>(null)
  const [mutationError, setMutationError] = useState('')
  const [saveNotice, setSaveNotice] = useState('')
  const [editing, setEditing] = useState<Note | 'new' | null>(null)
  const [pendingDelete, setPendingDelete] = useState<number | null>(null)
  const [query, setQuery] = useState('')
  const [chapterId, setChapterId] = useState('')
  const tab = selection.presetId === presetId ? selection.tab : 'flip'
  const tabs: { id: Tab; title: string }[] = [
    { id: 'flip', title: '关键条件对比' },
    { id: 'highfreq', title: '深圳卷高频易混' },
    { id: 'mine', title: '我的补充（' + items.length + '）' },
  ]

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setLoadError('')
    pitfallsRequest<{ items: Note[] }>('/api/pitfalls', { signal: controller.signal })
      .then(({ items }) => { if (!controller.signal.aborted) setItems(items) })
      .catch(() => { if (!controller.signal.aborted) setLoadError('读取个人易错点失败。') })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [loadId])

  function changeTab(next: Tab) {
    setSelection({ presetId, tab: next })
    setQuery('')
    setChapterId('')
  }

  function openEditor(next: Note | 'new') {
    changeTab('mine')
    setEditing(next)
    setPendingDelete(null)
    setMutationError('')
    setSaveNotice('')
  }

  async function save(draft: NoteDraft & { auto_classify: boolean }) {
    if (!editing || loading || mutation) return
    setMutation('save')
    const editingId = editing === 'new' ? undefined : editing.id
    try {
      const saved = await pitfallsRequest<Note>(editingId === undefined ? '/api/pitfalls' : '/api/pitfalls/' + editingId,
        jsonRequest(editingId === undefined ? 'POST' : 'PATCH', draft))
      setItems((current) => editingId === undefined ? [saved, ...current] : current.map((item) => item.id === editingId ? saved : item))
      setSaveNotice(saved.chapter_auto && saved.chapter_id ? chapterNotice(saved.chapter_id) : '')
      setEditing(null)
    } finally {
      setMutation(null)
    }
  }

  async function remove(id: number) {
    if (loading || mutation) return
    setMutation('delete')
    setMutationError('')
    try {
      await pitfallsRequest<void>('/api/pitfalls/' + id, { method: 'DELETE' })
      setItems((current) => current.filter((item) => item.id !== id))
      setPendingDelete(null)
      if (editing && editing !== 'new' && editing.id === id) setEditing(null)
    } catch (cause) {
      setMutationError(cause instanceof Error ? cause.message : '删除失败。')
    } finally {
      setMutation(null)
    }
  }

  const normalizedQuery = query.trim().toLocaleLowerCase()
  const currentBuiltins = builtins.filter((note) => (!chapterId || note.chapterIds.includes(chapterId)) && matches(note, normalizedQuery))
  const currentNotes = items.filter((note) => (!chapterId || (note.chapter_id ?? 'unassigned') === chapterId) && matches(note, normalizedQuery))
  const noteChapters = chapters.filter((chapter) => chapter.id !== 'chapter-0')
  const chapterOptions = tab === 'highfreq' ? noteChapters.filter((chapter) => builtins.some((note) => note.chapterIds.includes(chapter.id))) : noteChapters

  return <section className="pitfalls-panel" aria-label="易错点专题">
    <header className="pitfalls-heading">
      <h2>易错点专题</h2>
      <button className="jump" type="button" onClick={() => openEditor('new')} disabled={mutation !== null}>＋ 拍照／手动新增</button>
    </header>
    <Segmented items={tabs} value={tab} onChange={changeTab} label="易错点专题分类" prefix="pitfalls" />
    <div className="pitfalls-content" role="tabpanel" id="pitfalls-panel" aria-labelledby={'pitfalls-' + tab}>
      {tab === 'flip' && <FlipperPanel preset={preset} onSource={onSource} onLab={onLab} onRetest={onRetest} />}
      {tab !== 'flip' && <div className="pitfalls-filters">
        <label><span>关键词</span><input type="search" value={query} placeholder="搜索易错点"
          onChange={(event) => setQuery(event.target.value)} /></label>
        <label><span>章节</span><select value={chapterId} onChange={(event) => setChapterId(event.target.value)}>
          <option value="">全部章节</option>
          {chapterOptions.map((chapter) => <option key={chapter.id} value={chapter.id}>{chapterName(chapter)}</option>)}
          {tab === 'mine' && <option value="unassigned">未归章</option>}
        </select></label>
      </div>}
      {tab === 'highfreq' && <div className="pitfalls-grid">
        {currentBuiltins.length === 0 && <p className="pitfall-note">没有符合筛选条件的易错点。</p>}
        {currentBuiltins.map((note) => <article className="pitfall-card" key={note.id}>
          <header><h3>{note.title}</h3><span className="pitfall-tag">{note.chapterLabel}</span></header>
          <PitfallContents note={note} />
          <div className="pitfall-links" aria-label="已核对的教材出处">
            {note.sources.filter((source) => source.verified).map((source) => <button className="secondary" type="button"
              key={source.pdfPage} onClick={() => onSource(source.pdfPage, source.title)}
              title={source.title + '，PDF 第 ' + source.pdfPage + ' 页'}>
              {source.title} · 印刷 P.{source.printedPage}
            </button>)}
          </div>
        </article>)}
      </div>}
      <div className="pitfalls-mine" hidden={tab !== 'mine'}>
        {editing && <PitfallEditor key={editing === 'new' ? 'new' : editing.id} initial={editing === 'new' ? emptyNote : editing}
          chapters={noteChapters} modelUnavailable={modelUnavailable}
          busy={loading || mutation !== null} onSave={save} onCancel={() => setEditing(null)} />}
        {loading && <p className="pitfall-note" role="status">正在读取个人易错点…</p>}
        {loadError && <div className="pitfall-load-error">
          <p className="pitfall-error" role="alert">{loadError}</p>
          <button type="button" className="secondary" disabled={mutation !== null} onClick={() => setLoadId((id) => id + 1)}>重试</button>
        </div>}
        {mutationError && <p className="pitfall-error" role="alert">{mutationError}</p>}
        {saveNotice && <p className="pitfall-note" role="status">{saveNotice}</p>}
        {!loading && !loadError && currentNotes.length === 0 && <p className="pitfall-note">
          {query || chapterId ? '没有符合筛选条件的个人易错点。' : '还没有个人易错点。'}
        </p>}
        <div className="pitfalls-grid">
          {currentNotes.map((note) => {
            const chapter = chapters.find((item) => item.id === note.chapter_id)
            return <article className="pitfall-card" key={note.id}>
              <header><h3><MathText text={note.title} /></h3><span className="pitfall-tag">我的补充</span></header>
              {chapter && <p className="pitfall-note">{chapterName(chapter)}</p>}
              <PitfallContents note={note} />
              <div className="pitfall-links">
                {note.pdf_page !== null && <button type="button" className="secondary"
                  onClick={() => onSource(note.pdf_page!, '个人参考页')}>个人参考 · PDF {note.pdf_page}</button>}
                {pendingDelete === note.id ? <>
                  <button type="button" className="secondary pitfall-remove" disabled={mutation !== null || loading}
                    onClick={() => void remove(note.id)}>确认删除</button>
                  <button type="button" className="secondary" disabled={mutation !== null} onClick={() => setPendingDelete(null)}>取消</button>
                </> : <>
                  <button type="button" className="secondary" disabled={mutation !== null || loading} onClick={() => openEditor(note)}>编辑</button>
                  <button type="button" className="secondary" disabled={mutation !== null || loading}
                    onClick={() => { setMutationError(''); setPendingDelete(note.id) }}>删除</button>
                </>}
              </div>
            </article>
          })}
        </div>
      </div>
    </div>
  </section>
}
