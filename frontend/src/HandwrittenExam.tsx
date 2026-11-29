import { useEffect, useRef, useState, type FormEvent } from 'react'
import { MathText } from './MathText'
import { ThinkingOrb } from './workbench-ui'
import './handwritten-exam.css'

type Confidence = 0.6 | 0.8 | 0.95
type PaperQuestion = { id: string; title: string; steps: { id: string; prompt: string; choices?: { value: string; label: string }[] }[] }
type Reading = { question_id: string; transcription: string; answers: Record<string, string>; confidence: Confidence | null }
type Handwriting = { enabled: boolean; questions: Reading[]; original_questions?: Reading[]; warnings: string[]; revision: number }
type Upload = { name: string; data_url: string; bytes: number; kind: 'image' | 'pdf'; id: number }
type PageItem = { id: number; label: string }
const fileLimit = 12
const mib = 1024 * 1024
const imageLimit = 6 * mib
const totalLimit = 20 * mib
const pdfLimit = totalLimit

async function request<T>(url: string, method = 'GET', body?: object, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { method, signal, ...(body && { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) })
  if (!response.ok) {
    const detail: unknown = await response.json().then((data) => data.detail).catch(() => null)
    throw new Error(typeof detail === 'string' ? detail : `手写答卷请求失败（${response.status}）。`)
  }
  return response.json() as Promise<T>
}

async function readPage(file: File, id: number): Promise<Upload> {
  const header = new Uint8Array(await file.slice(0, 8).arrayBuffer())
  const match = (signature: number[]) => signature.every((byte, index) => header[index] === byte)
  const mime = match([37, 80, 68, 70, 45]) ? 'application/pdf'
    : match([137, 80, 78, 71, 13, 10, 26, 10]) ? 'image/png' : match([255, 216, 255]) ? 'image/jpeg' : ''
  if (!mime) throw new Error(`${file.name} 不是有效的 PNG、JPEG 或 PDF。`)
  const kind = mime === 'application/pdf' ? 'pdf' : 'image'
  const limit = kind === 'pdf' ? pdfLimit : imageLimit
  if (file.size > limit) throw new Error(`${file.name} 超过 ${limit / mib} MiB。请缩小后重试。`)
  const data_url = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => typeof reader.result === 'string' ? resolve(reader.result) : reject(new Error('读取文件失败。'))
    reader.onerror = () => reject(new Error('读取文件失败。'))
    reader.readAsDataURL(file.slice(0, file.size, mime))
  })
  return { name: file.name, data_url, bytes: file.size, id, kind }
}

function moveItem<T>(list: T[], index: number, offset: number): T[] {
  const target = index + offset
  if (target < 0 || target >= list.length) return list
  return list.map((item, at) => at === index ? list[target] : at === target ? list[index] : item)
}

function PageOrder({ items, disabled, onMove, onRemove }: {
  items: PageItem[]; disabled: boolean; onMove: (index: number, offset: number) => void; onRemove: (id: number) => void
}) {
  return <ol aria-label="答卷识别顺序" className="handwritten-pages">
    {items.map(({ id, label }, index) => <li key={id}>
      <span>{label}</span>
      <button className="secondary" type="button" disabled={disabled || index === 0} aria-label={`上移 ${label}`} onClick={() => onMove(index, -1)}>上移</button>
      <button className="secondary" type="button" disabled={disabled || index === items.length - 1} aria-label={`下移 ${label}`} onClick={() => onMove(index, 1)}>下移</button>
      <button className="secondary" type="button" disabled={disabled} aria-label={`移除 ${label}`} onClick={() => onRemove(id)}>移除</button>
    </li>)}
  </ol>
}

export function HandwrittenExam<T>({ examId, status, questions, modelUnavailable, timeUp, paused, timerBusy, duration, onMode, onGraded }: {
  examId: string; status: 'active' | 'submitted' | 'expired'; questions: PaperQuestion[]; modelUnavailable: boolean
  timeUp: boolean; paused: boolean; timerBusy: boolean; duration: string
  onMode: (examId: string, enabled: boolean) => void; onGraded: (record: T) => void
}) {
  const base = `/api/practice/exams/${encodeURIComponent(examId)}/handwritten`
  const [saved, setSaved] = useState<Handwriting>()
  const [edits, setEdits] = useState<Record<string, Reading>>({})
  const [editingText, setEditingText] = useState<string>()
  const [uploads, setUploads] = useState<Upload[]>([])
  const [pdfOrder, setPdfOrder] = useState<number[]>([])
  const [operation, setOperation] = useState<'mode' | 'read' | 'ocr' | 'grade'>()
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [retry, setRetry] = useState(0)
  const picker = useRef<HTMLInputElement>(null)
  const requestId = useRef(0)
  const currentRequest = useRef<AbortController>(null)
  const isPdf = uploads[0]?.kind === 'pdf'
  const editingLocked = Boolean(operation) || paused || timerBusy

  function load(data: Handwriting) {
    setSaved(data)
    setEdits(Object.fromEntries(data.questions.map((row) => [row.question_id, row])))
  }

  useEffect(() => {
    const controller = new AbortController()
    setError('')
    request<Handwriting>(base, 'GET', undefined, controller.signal).then((data) => {
      if (!controller.signal.aborted) { load(data); onMode(examId, data.enabled) }
    }).catch((cause: unknown) => {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : '无法读取手写答卷。')
    })
    return () => { controller.abort(); currentRequest.current?.abort() }
  }, [base, examId, onMode, retry])

  async function chooseMode(enabled: boolean) {
    if (editingLocked || timeUp) return
    setOperation('mode')
    setError('')
    try {
      const data = await request<Handwriting>(`${base}/mode`, 'PUT', { enabled })
      load(data)
      onMode(examId, data.enabled)
      setNotice(enabled ? '已切换为纸笔作答。可下载试卷，写完后上传核对。' : '')
    } catch (cause) { setError(cause instanceof Error ? cause.message : '切换作答方式失败。') }
    finally { setOperation(undefined) }
  }

  async function addFiles(files: File[]) {
    if (!files.length || editingLocked) return
    setOperation('read')
    setError('')
    const controller = new AbortController()
    currentRequest.current = controller
    try {
      if (files.length + uploads.length > fileLimit) throw new Error(`一次最多上传 ${fileLimit} 页。`)
      const selected = await Promise.all(files.map((file) => readPage(file, ++requestId.current)))
      const next = [...uploads, ...selected]
      const includesPdf = next.some((file) => file.kind === 'pdf')
      if (includesPdf && next.length !== 1) throw new Error('一次可上传一份 PDF，或多张图片。请先移除已有文件。')
      if (next.reduce((sum, page) => sum + page.bytes, 0) > totalLimit) throw new Error(`文件总大小不能超过 ${totalLimit / mib} MiB。`)
      if (includesPdf) {
        const { page_count } = await request<{ page_count: number }>(`${base}/inspect`, 'POST',
          { pages: next.map(({ name, data_url }) => ({ name, data_url })) }, controller.signal)
        if (!controller.signal.aborted) setPdfOrder(Array.from({ length: page_count }, (_, index) => index + 1))
      }
      if (!controller.signal.aborted) setUploads(next)
    } catch (cause) { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : '读取答卷失败。') }
    finally { if (!controller.signal.aborted) setOperation(undefined) }
  }

  async function transcribe() {
    if (editingLocked || !uploads.length || (isPdf && !pdfOrder.length)) return
    const controller = new AbortController()
    currentRequest.current = controller
    setOperation('ocr')
    setError('')
    setNotice('')
    try {
      const data = await request<Handwriting>(`${base}/transcribe`, 'POST', {
        pages: uploads.map(({ name, data_url }) => ({ name, data_url })), ...(isPdf && { page_order: pdfOrder }),
      }, controller.signal)
      if (!controller.signal.aborted) {
        load(data)
        setEditingText(undefined)
        setNotice('已完成转写。请核对题号、数值和无法辨认处，再提交批改。')
      }
    } catch (cause) { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : '答卷识别失败。') }
    finally { if (!controller.signal.aborted) setOperation(undefined) }
  }

  function reading(id: string): Reading {
    return edits[id] ?? { question_id: id, transcription: '', answers: {}, confidence: null }
  }

  function change(id: string, update: (row: Reading) => Reading) {
    if (editingLocked) return
    setEdits((latest) => ({ ...latest, [id]: update(latest[id] ?? { question_id: id, transcription: '', answers: {}, confidence: null }) }))
  }

  async function grade(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (operation || timerBusy || !saved?.enabled) return
    const rows = questions.map((question) => reading(question.id)).filter((row) => row.transcription.trim() || Object.values(row.answers).some((value) => value.trim()))
    if (!rows.length) { setError('至少填写一道题的手写过程或待评答案。'); return }
    const controller = new AbortController()
    currentRequest.current = controller
    setOperation('grade')
    setError('')
    setNotice('')
    try {
      const result = await request<T & { handwritten?: Handwriting }>(`${base}/grade`, 'POST',
        { questions: rows, revision: saved.revision }, controller.signal)
      if (!controller.signal.aborted) {
        if (result.handwritten) load(result.handwritten)
        setEditingText(undefined)
        setNotice('批改完成。可继续修正误认的数字或选项，再重新批改。')
        onGraded(result)
      }
    } catch (cause) { if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : '手写答卷批改失败。') }
    finally { if (!controller.signal.aborted) setOperation(undefined) }
  }

  if (!saved) return <section className="practice-card" aria-label="作答方式">
    {error ? <><p role="alert" className="practice-error">{error}</p><button type="button" className="secondary" onClick={() => setRetry(retry + 1)}>重试读取作答方式</button></>
      : <p role="status" className="practice-note">正在读取作答方式…</p>}
  </section>
  if (status !== 'active' && !saved.enabled) return null

  return <section className={`practice-card handwritten-exam has-beam${operation === 'ocr' || operation === 'grade' ? ' beam-active' : ''}`} aria-label="手写答卷工作区">
    <header className="practice-row"><h3>作答方式</h3>
      {status === 'active' && <div className="handwritten-inline" role="group" aria-label="选择作答方式">
        <button className="secondary" type="button" aria-pressed={!saved.enabled} disabled={editingLocked || timeUp}
          onClick={() => void chooseMode(false)}>在线填写</button>
        <button className="secondary" type="button" aria-pressed={saved.enabled} disabled={editingLocked || timeUp || saved.enabled}
          onClick={() => void chooseMode(true)}>纸笔作答与上传</button>
      </div>}
    </header>
    {error && <p className="practice-error" role="alert">{error}</p>}
    {saved.enabled && <>
      <p className="practice-note">闭卷手算 · {duration}。作答结束后上传照片或 PDF。识别只转写答卷，分数由既有采分点计算。</p>
      {status === 'active' && timeUp && <p className="practice-note" role="status">纸笔作答时间已到，请上传已完成的答卷。</p>}
      {status === 'active' && <><div className="handwritten-inline">
        <button className="secondary" type="button" disabled={editingLocked || modelUnavailable} onClick={() => picker.current?.click()}>添加答卷图片或 PDF</button>
        <input hidden ref={picker} type="file" multiple accept="image/png,image/jpeg,application/pdf,.png,.jpg,.jpeg,.pdf" onChange={(event) => {
          const files = Array.from(event.currentTarget.files ?? [])
          event.currentTarget.value = ''
          void addFiles(files)
        }} />
        <span className="practice-note">最多 12 页，可调整识别顺序</span>
      </div>
      {modelUnavailable && <p className="practice-note">配置模型后可识图。也可直接填写下方待评答案。</p>}
      {isPdf && <p className="practice-note">{uploads[0].name} <button type="button" className="secondary" disabled={editingLocked}
        onClick={() => { setUploads([]); setPdfOrder([]) }}>更换 PDF</button></p>}
      {uploads.length > 0 && <PageOrder disabled={editingLocked}
        items={isPdf ? pdfOrder.map((id) => ({ id, label: `PDF 第 ${id} 页` })) : uploads.map(({ id, name }) => ({ id, label: name }))}
        onMove={(index, offset) => isPdf ? setPdfOrder((list) => moveItem(list, index, offset)) : setUploads((list) => moveItem(list, index, offset))}
        onRemove={(id) => isPdf ? setPdfOrder((list) => list.filter((page) => page !== id)) : setUploads((list) => list.filter((page) => page.id !== id))} />}
      {uploads.length > 0 && <button className="jump" type="button" disabled={editingLocked || modelUnavailable || (isPdf && !pdfOrder.length)}
        onClick={() => void transcribe()}>识别手写答卷</button>}</>}
      {(operation || notice) && <p className="handwritten-inline practice-note" role="status">
        {operation && <ThinkingOrb busy />}{operation === 'ocr' ? '正在逐页识别答卷…' : operation === 'read' ? '正在读取答卷文件…'
          : operation === 'grade' ? '正在按采分点批改…' : operation === 'mode' ? '正在切换作答方式…' : notice}
      </p>}
      {saved.warnings.length > 0 && <ul className="handwritten-warnings">{saved.warnings.map((message, index) => <li key={index}>{message}</li>)}</ul>}
      <form className="handwritten-review" aria-label="核对手写答卷" onSubmit={grade}>
        <h3>按题核对识别结果</h3>
        <fieldset className="handwritten-review-fields" aria-label="手写答卷内容" disabled={editingLocked}>
        {questions.map((question, index) => {
          const row = reading(question.id)
          const original = saved.original_questions?.find((entry) => entry.question_id === question.id)
          const changed = original && (original.transcription !== row.transcription || question.steps.some((step) => original.answers[step.id] !== row.answers[step.id]))
          const hasAnswer = Object.values(row.answers).some((value) => value.trim())
          return <details className="handwritten-question" key={question.id} open={questions.length === 1 ? true : undefined}>
            <summary>第 {index + 1} 题 · {question.title} {hasAnswer && <span className="handwritten-tag">已填写</span>}</summary>
            <p className="practice-note">手写过程</p>
            {editingText === question.id ? <label>原文<textarea rows={3} maxLength={12000} value={row.transcription}
              onChange={(event) => change(question.id, (current) => ({ ...current, transcription: event.target.value }))} /></label>
              : <div className="handwritten-transcription"><MathText text={row.transcription || '暂无转写'} literal /></div>}
            <button className="secondary" type="button" onClick={() => setEditingText(editingText === question.id ? undefined : question.id)}>
              {editingText === question.id ? '完成编辑看排版' : '编辑原文本'}</button>
            {changed && <details><summary>查看原始识别结果</summary><div className="handwritten-transcription"><MathText text={original.transcription || '暂无转写'} literal /></div>
              {question.steps.filter((step) => original.answers[step.id] !== row.answers[step.id]).map((step) => <p key={step.id} className="practice-note">
                <MathText text={step.prompt} /> · 原识别 <MathText text={original.answers[step.id] || '空白'} literal />
              </p>)}
            </details>}
            <div className="handwritten-fields">{question.steps.map((step) => <label key={step.id}><span><MathText text={step.prompt} /></span>
              <input maxLength={80} value={row.answers[step.id] ?? ''}
                placeholder={step.choices?.length ? '填写选项编号或由识别结果带入' : '填写待评答案'}
                onChange={(event) => change(question.id, (current) => ({ ...current, answers: { ...current.answers, [step.id]: event.target.value } }))} />
            </label>)}</div>
            <label>第 {index + 1} 题把握度<select value={row.confidence ?? ''}
              onChange={(event) => change(question.id, (current) => ({ ...current, confidence: event.target.value ? Number(event.target.value) as Confidence : null }))}>
              <option value="">选择把握度</option><option value="0.6">60%</option><option value="0.8">80%</option><option value="0.95">95%</option>
            </select></label>
          </details>
        })}
        </fieldset>
        <button className="jump" type="submit" disabled={Boolean(operation) || timerBusy}>{status === 'submitted' ? '重新批改' : '确认并批改'}</button>
      </form>
    </>}
  </section>
}
