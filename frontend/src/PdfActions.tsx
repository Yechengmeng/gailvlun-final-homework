import { useState } from 'react'

export function PdfActions({ url, filename, label, fallbackLabel = '打开 A4 打印预览' }: {
  url: string; filename: string; label: string; fallbackLabel?: string
}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')

  async function download() {
    setPending(true)
    setError('')
    try {
      const response = await fetch(url)
      if (!response.ok) {
        const detail: unknown = await response.json().then((data) => data.detail).catch(() => null)
        throw new Error(typeof detail === 'string' ? detail : `PDF 导出失败（${response.status}）。`)
      }
      if (!(response.headers.get('Content-Type') ?? '').startsWith('application/pdf')) throw new Error('服务未返回 PDF。')
      const link = document.createElement('a')
      const objectUrl = URL.createObjectURL(await response.blob())
      link.href = objectUrl
      link.download = filename
      document.body.append(link)
      link.click()
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 30_000)
    } catch (cause) {
      setError(cause instanceof Error && !(cause instanceof TypeError) ? cause.message : 'PDF 导出失败，请检查本地服务。')
    } finally {
      setPending(false)
    }
  }

  return <div className="pdf-actions">
    <button className="jump" type="button" disabled={pending} onClick={() => void download()}>{pending ? '正在生成 A4 PDF…' : label}</button>
    <a className="secondary" href={`${url}${url.includes('?') ? '&' : '?'}format=html`} target="_blank" rel="noopener">{fallbackLabel}</a>
    {error && <p className="pdf-error" role="alert">{error} 可用旁边的 A4 打印预览。</p>}
  </div>
}
