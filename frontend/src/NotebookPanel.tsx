import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ChapterPicker, chapterNotice, useChapterChoice } from './ChapterPicker'
import { ImageInput } from './ImageInput'
import { MathText } from './MathText'
import { PdfActions } from './PdfActions'
import { ThinkingOrb } from './workbench-ui'
import { notebookRequest, type Mistake, type MistakeDraft, type MistakeList, type MistakeSource } from './notebookApi'
import './notebook-panel.css'

type Chapter = { id: string; title: string; number?: string }
type Filter = 'all' | 'unmastered' | 'due' | 'overconfident'
const empty: MistakeDraft = { title: '', chapter_id: null, error_tag: '', problem: '', wrong_attempt: '', right_method: '', reminder: '' }
const sourceNames: Record<MistakeSource, string> = { diagnosis: '错题诊断', quiz: '靶向微测', exam: '模拟卷', manual: '手动／识图录入' }
const filters: { id: Filter; title: string }[] = [
  { id: 'all', title: '全部' }, { id: 'unmastered', title: '未掌握' },
  { id: 'due', title: '到期复盘' }, { id: 'overconfident', title: '曾很有把握却做错' },
]
const fields = [
  ['problem', '原题'], ['wrong_attempt', '我的错解'], ['right_method', '正确关键思路'], ['reminder', '易错提醒与笔记'],
] as const
const blockStyles = {
  problem: { className: 'problem', mark: '' }, wrong_attempt: { className: 'wrong', mark: '✕' },
  right_method: { className: 'right', mark: '✓' }, reminder: { className: 'reminder', mark: '⚑' },
}

function Contents({ item, literal }: { item: MistakeDraft; literal?: boolean }) {
  return <dl className="notebook-contents">{fields.map(([field, label]) => {
    const value = item[field]
    if (!value?.trim()) return null
    const { className, mark } = blockStyles[field]
    const heading = field === 'right_method' && (!('source_type' in item) || item.source_type === 'manual') ? '个人笔记中的做法' : label
    const linePrefix = field === 'wrong_attempt' ? value.match(/^第\s*\d+\s*行\s*[：:]/)?.[0] : undefined
    const parts = field === 'right_method' ? value.split(/(^[ \t]*(?:代码核对\s*[：:]|精确概率)[^\r\n]*)/m) : [value.slice(linePrefix?.length ?? 0)]
    return <div className={`notebook-block-${className}`} key={field}>
      <dt>{mark && <span aria-hidden="true">{mark} </span>}{heading}</dt>
      <dd>{linePrefix && <strong className="notebook-error-line">{linePrefix}</strong>}
        {parts.map((part, index) => index % 2 ? <strong className="notebook-conclusion" key={index}><MathText text={part} literal={literal} /></strong>
          : <MathText text={part} literal={literal} key={index} />)}
      </dd>
    </div>
  })}</dl>
}

function Editor({ existing, chapters, modelUnavailable, onCancel, onSaved }: {
  existing?: Mistake; chapters: Chapter[]; modelUnavailable: boolean; onCancel: () => void; onSaved: (item: Mistake) => void
}) {
  const [draft, setDraft] = useState<MistakeDraft>(existing ?? empty)
  const chapterChoice = useChapterChoice(chapters, existing?.chapter_id, Boolean(existing))
  const [editing, setEditing] = useState(true)
  const [reading, setReading] = useState(false)
  const [recognizing, setRecognizing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const recognition = useRef<AbortController>(null)
  useEffect(() => () => recognition.current?.abort(), [])
  const pending = reading || recognizing || saving || chapterChoice.pending
  const haveContents = fields.some(([key]) => draft[key]?.trim())
  const change = <K extends keyof MistakeDraft>(field: K, value: MistakeDraft[K]) => setDraft((current) => ({ ...current, [field]: value }))

  async function recognize(payload: { image_data_url: string }) {
    recognition.current?.abort()
    const controller = new AbortController()
    recognition.current = controller
    setRecognizing(true)
    setError('')
    setNotice('')
    try {
      const data = await notebookRequest<Omit<MistakeDraft, 'error_tag'> & { chapter_auto?: boolean }>('/api/tools/ocr-mistake', 'POST', payload, controller.signal)
      if (controller.signal.aborted) return
      setDraft((current) => ({ ...current, title: data.title || current.title,
        problem: data.problem || current.problem, wrong_attempt: data.wrong_attempt || current.wrong_attempt,
        right_method: data.right_method || current.right_method, reminder: data.reminder || current.reminder }))
      chapterChoice.fromImage(data.chapter_id, data.chapter_auto)
      setEditing(false)
      setNotice('已识别。请核对数值、公式和无法辨认处。')
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : '图片识别失败。')
    } finally {
      if (!controller.signal.aborted) setRecognizing(false)
    }
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (pending) return
    if (!draft.title.trim() || !draft.problem.trim()) {
      setEditing(true)
      setError('请填写标题和原题。')
      return
    }
    const body = { title: draft.title.trim(), ...chapterChoice.request, error_tag: draft.error_tag.trim(),
      problem: draft.problem.trim(), wrong_attempt: draft.wrong_attempt.trim(), right_method: draft.right_method.trim(), reminder: draft.reminder.trim() }
    setSaving(true)
    setError('')
    try {
      const item = existing
        ? await notebookRequest<Mistake>(`/api/mistakes/${encodeURIComponent(existing.id)}`, 'PATCH', body)
        : await notebookRequest<Mistake>('/api/mistakes', 'POST', body)
      onSaved(item)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '保存失败。')
      setSaving(false)
    }
  }

  return <form className={`notebook-card notebook-editor has-beam${reading || recognizing ? ' beam-active' : ''}`} onSubmit={save} aria-label="错题编辑器">
    <header className="notebook-row"><h3>{existing ? '编辑错题' : '新增错题'}</h3>
      <button className="secondary" type="button" disabled={saving} onClick={onCancel}>关闭编辑器</button></header>
    <ImageInput className="notebook-uploader" label="错题照片" buttonLabel="上传错题图片" disabled={modelUnavailable || pending}
      onReading={setReading} onImage={recognize} onError={setError}>
      {modelUnavailable && <p className="notebook-note">配置模型后可识图，也可直接填写。</p>}
    </ImageInput>
    {(reading || recognizing || notice) && <p className="notebook-row notebook-note" role="status">
      {(reading || recognizing) && <ThinkingOrb busy />}{reading ? '正在读取图片…' : recognizing ? '正在识别错题图片…' : notice}
    </p>}
    <fieldset className="notebook-fields" disabled={pending}>
      {editing ? <label>标题<input required maxLength={160} value={draft.title} onChange={(event) => change('title', event.target.value)} /></label>
        : <strong><MathText text={draft.title || '待填写标题'} literal /></strong>}
      <ChapterPicker choice={chapterChoice} title={draft.title} label="归属章节" text={[draft.error_tag, ...fields.map(([key]) => draft[key])].join('\n')} />
      {editing && <label>错因标签<input value={draft.error_tag} maxLength={200} onChange={(event) => change('error_tag', event.target.value)} /></label>}
      {editing && fields.map(([key, label]) => <label key={key}>{label}<textarea rows={3} required={key === 'problem'} maxLength={key === 'problem' ? 6000 : 12000}
        value={draft[key]} onChange={(event) => change(key, event.target.value)} /></label>)}
    </fieldset>
    {!editing && <div aria-label="错题排版预览"><Contents item={draft} literal /></div>}
    {error && <p className="pdf-error" role="alert">{error}</p>}
    <div className="notebook-row">
      {(haveContents || !editing) && <button className="secondary" type="button" disabled={pending} onClick={() => setEditing(!editing)}>
        {editing ? '完成编辑看排版' : '编辑原文本'}
      </button>}
      <button className="jump" type="submit" disabled={pending}>{saving ? '正在保存…' : '保存错题'}</button>
    </div>
  </form>
}

export function NotebookPanel({ chapters, modelUnavailable, revision, onChanged, onSource, onRetest }: {
  chapters: Chapter[]; modelUnavailable: boolean; revision: number; onChanged: () => void
  onSource: (page: number, title?: string) => void; onRetest: (item: Mistake) => void
}) {
  const [status, setStatus] = useState<Filter>('all')
  const [chapter, setChapter] = useState('')
  const [source, setSource] = useState('')
  const [query, setQuery] = useState('')
  const [result, setResult] = useState<{ key: string; data?: MistakeList; error?: string }>()
  const [editor, setEditor] = useState<Mistake | 'new'>()
  const [note, setNote] = useState<{ id: number; text: string }>()
  const [removing, setRemoving] = useState<number>()
  const [pending, setPending] = useState<number>()
  const [error, setError] = useState('')
  const [saveNotice, setSaveNotice] = useState('')
  const scroll = useRef<HTMLDivElement>(null)
  const params = new URLSearchParams({ status: status === 'unmastered' ? 'unmastered' : 'all' })
  if (status === 'due') params.set('due_only', 'true')
  if (status === 'overconfident') params.set('overconfident', 'true')
  if (chapter) params.set('chapter_id', chapter)
  if (source) params.set('source_type', source)
  if (query.trim()) params.set('q', query.trim())
  const key = params.toString()
  const current = result?.key === key ? result : undefined

  useEffect(() => { if (editor) scroll.current?.scrollTo({ top: 0 }) }, [editor])

  useEffect(() => {
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      notebookRequest<MistakeList>(`/api/mistakes?${key}`, 'GET', undefined, controller.signal).then((data) => {
        if (!controller.signal.aborted) setResult({ key, data })
      }).catch((cause: unknown) => {
        if (!controller.signal.aborted) setResult({ key, error: cause instanceof Error ? cause.message : '读取错题本失败。' })
      })
    }, 150)
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [key, revision])

  async function mutate(id: number, body?: object) {
    if (pending) return
    setPending(id)
    setError('')
    try {
      await notebookRequest(`/api/mistakes/${encodeURIComponent(id)}`, body ? 'PATCH' : 'DELETE', body)
      if (note?.id === id) setNote(undefined)
      setRemoving(undefined)
      onChanged()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '更新错题失败。')
    } finally { setPending(undefined) }
  }

  const groups = new Map<string | null, Mistake[]>()
  for (const item of current?.data?.items ?? []) {
    const group = groups.get(item.chapter_id)
    if (group) group.push(item)
    else groups.set(item.chapter_id, [item])
  }
  const orderedGroups = [...groups].sort(([a], [b]) => (a ?? 'z').localeCompare(b ?? 'z', 'zh-CN', { numeric: true }))
  return <section className="panel conversation notebook-panel" aria-labelledby="notebook-heading">
    <div className="panel-heading notebook-row"><h2 id="notebook-heading">错题本</h2>
      <button className="secondary" type="button" onClick={() => { setSaveNotice(''); setEditor('new') }}>新增错题（拍照／手动）</button></div>
    <div className="notebook-scroll" ref={scroll}>
      <div className="notebook-toolbar notebook-card">
        <div className="notebook-row" role="group" aria-label="按掌握情况筛选">
          {filters.map((filter) => <button key={filter.id} type="button" className="secondary" aria-pressed={filter.id === status}
            onClick={() => setStatus(filter.id)}>{filter.title}</button>)}
        </div>
        <div className="notebook-row notebook-filters">
          <label>章节<select value={chapter} onChange={(event) => setChapter(event.target.value)}>
            <option value="">全部章节</option>{chapters.map((item) => <option key={item.id} value={item.id}>{item.number} {item.title}</option>)}
          </select></label>
          <label>来源<select value={source} onChange={(event) => setSource(event.target.value)}>
            <option value="">全部来源</option>{Object.entries(sourceNames).map(([id, title]) => <option value={id} key={id}>{title}</option>)}
          </select></label>
          <label>搜索<input type="search" value={query} maxLength={160} placeholder="题干、错因或笔记" onChange={(event) => setQuery(event.target.value)} /></label>
        </div>
        <PdfActions url={`/api/mistakes/export/pdf?${key}`} filename="hit-probability-mistakes.pdf" label="导出 A4 复盘手册 PDF" />
      </div>
      {editor && <Editor key={editor === 'new' ? 'new' : editor.id} existing={editor === 'new' ? undefined : editor} {...{ chapters, modelUnavailable }}
        onCancel={() => setEditor(undefined)} onSaved={(item) => {
          setEditor(undefined)
          setSaveNotice(item.chapter_auto && item.chapter_id ? chapterNotice(item.chapter_id) : '')
          onChanged()
        }} />}
      {saveNotice && <p className="notebook-note" role="status">{saveNotice}</p>}
      {error && <p className="pdf-error" role="alert">{error}</p>}
      {!current && <p className="notebook-note" role="status">正在读取错题本…</p>}
      {current?.error && <p className="pdf-error" role="alert">{current.error} <button className="secondary" type="button" onClick={onChanged}>重试</button></p>}
      {current?.data && <p className="notebook-note" role="status">符合筛选的错题 {current.data.count} 道 · 共 {current.data.total} 道</p>}
      {current?.data && !current.data.count && <p className="notebook-note">没有符合条件的错题。诊断发现的错步会自动收录，也可以手动添加或从交卷结果选题加入。</p>}
      {orderedGroups.map(([id, items]) => {
        const entry = chapters.find((item) => item.id === id)
        return <section className="notebook-group" key={id ?? 'other'}>
          <h3>{entry ? `${entry.number ?? ''} ${entry.title}` : '未归章'} <small>{items.length} 道</small></h3>
          {items.map((item) => <article className="notebook-card" key={item.id}>
            <header className="notebook-row"><h4><MathText text={item.title} /></h4>
              <span className="notebook-badge">{sourceNames[item.source_type]}</span>
              {item.error_tag && <span className="notebook-badge notebook-error-tag"><MathText text={item.error_tag} /></span>}
              {item.due_review && !item.mastered && <span className="notebook-badge notebook-warning">到期复盘</span>}
              {item.high_confidence_wrong && item.confidence != null && <span className="notebook-badge notebook-warning">
                把握度 {Math.round(item.confidence * 100)}% 却做错</span>}</header>
            <Contents item={item} />
            {note?.id === item.id && <form className="notebook-note-editor" onSubmit={(event) => { event.preventDefault(); void mutate(item.id, { reminder: note.text }) }}>
              <label>个人提醒<textarea rows={3} value={note.text} maxLength={12000} onChange={(event) => setNote({ id: item.id, text: event.target.value })} /></label>
              <button type="submit" className="jump" disabled={Boolean(pending)}>保存提醒</button>
              <button type="button" className="secondary" onClick={() => setNote(undefined)}>取消</button>
            </form>}
            <div className="notebook-row notebook-references">
              {item.references.filter((reference) => reference.verified === true).map((reference) => <button
                key={`${reference.pdf_page}-${reference.title}`} type="button" className="secondary notebook-reference" onClick={() => onSource(reference.pdf_page, reference.title)}>
                <MathText text={`${reference.title} · P.${reference.printed_page}`} />
              </button>)}
            </div>
            <div className="notebook-row notebook-actions">
              <button type="button" className="secondary notebook-retest" onClick={() => onRetest(item)}>{item.retest_case ? '再测一次' : '重做诊断'}</button>
              <button type="button" className="secondary notebook-mastered" aria-pressed={item.mastered} disabled={Boolean(pending)}
                onClick={() => void mutate(item.id, { mastered: !item.mastered })}>{item.mastered ? '已掌握' : '未掌握'}</button>
              <button type="button" className="secondary" onClick={() => setNote({ id: item.id, text: item.reminder })}>编辑提醒</button>
              <button type="button" className="secondary" onClick={() => { setSaveNotice(''); setEditor(item) }}>编辑错题</button>
              {removing === item.id ? <><button type="button" className="secondary notebook-warning" disabled={Boolean(pending)} onClick={() => void mutate(item.id)}>确认删除</button>
                <button type="button" className="secondary" onClick={() => setRemoving(undefined)}>取消删除</button></> :
                <button type="button" className="secondary notebook-delete" onClick={() => setRemoving(item.id)}>删除</button>}
            </div>
          </article>)}
        </section>
      })}
    </div>
  </section>
}
