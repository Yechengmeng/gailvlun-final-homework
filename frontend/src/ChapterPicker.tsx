import { useEffect, useRef, useState } from 'react'
import { ThinkingOrb } from './workbench-ui'

type Chapter = { id: string; title: string; number?: string | number }

export function chapterNotice(id: string) {
  return `已自动归类至第 ${id.replace('chapter-', '')} 章，可手动调整。`
}

export function useChapterChoice(chapters: Chapter[], initial?: string | null, editing = false) {
  const [value, setValue] = useState(initial ?? (editing ? 'none' : 'auto'))
  const [notice, setNotice] = useState('')
  const [pending, setPending] = useState(false)
  const current = useRef<AbortController>(null)
  useEffect(() => () => current.current?.abort(), [])

  const available = chapters.filter(({ id }) => /^chapter-[1-9]$/.test(id))
  function apply(id: string | null | undefined, automatic = true) {
    if (!id || !/^chapter-[1-9]$/.test(id)) return false
    setValue(id)
    setNotice(automatic ? chapterNotice(id) : '')
    return true
  }
  function choose(next: string) {
    setValue(next)
    setNotice('')
  }
  async function suggest(title: string, text: string) {
    if (pending || !(title.trim() || text.trim())) return
    const controller = new AbortController()
    current.current = controller
    setPending(true)
    setNotice('')
    try {
      const response = await fetch('/api/pitfalls/classify', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title: title.trim(), text: text.trim() }),
        signal: controller.signal,
      })
      if (!response.ok) throw new Error('无法建议章节，可手动选择或保存时重试。')
      const data: { chapter_id: string | null } = await response.json()
      if (!controller.signal.aborted && !apply(data.chapter_id)) setNotice('暂时无法确定所属章节，可手动选择。')
    } catch {
      if (!controller.signal.aborted) setNotice('无法建议章节，可手动选择或保存时重试。')
    } finally {
      if (!controller.signal.aborted) setPending(false)
    }
  }
  return {
    available, value, notice, pending, choose, suggest,
    request: { chapter_id: value.startsWith('chapter-') ? value : null, auto_classify: value === 'auto' },
    fromImage: (id: string | null, automatic?: boolean) => { if (value === 'auto') apply(id, automatic) },
  }
}

export function ChapterPicker({ choice, title, text, label = '章节' }: {
  choice: ReturnType<typeof useChapterChoice>; title: string; text: string; label?: string
}) {
  return <div className="chapter-picker">
    <label>{label}<select value={choice.value} onChange={(event) => choice.choose(event.target.value)}>
      <option value="auto">自动识别归类（保存时自动匹配）</option>
      <option value="none">不归章（手动留空）</option>
      {choice.available.map((chapter) => <option key={chapter.id} value={chapter.id}>{chapter.number} {chapter.title}</option>)}
    </select></label>
    <div className="chapter-picker-actions">
      <button className="secondary" type="button" disabled={choice.pending || !(title.trim() || text.trim())}
        onClick={() => void choice.suggest(title, text)}>智能归类</button>
      {choice.pending ? <small role="status"><ThinkingOrb busy size={14} /> 正在匹配章节…</small>
        : choice.notice && <small role="status">{choice.notice}</small>}
    </div>
  </div>
}
