import { useEffect, useState, type ReactNode } from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { studentText } from './studentText'
import { parseMath } from './math-format.js'

function renderFormula(latex: string, displayMode: boolean) {
  if (!latex.trim() || latex.length > 1200) return
  try {
    return katex.renderToString(latex, { displayMode, trust: false, strict: 'ignore', maxExpand: 100, maxSize: 10 })
  } catch {
    return
  }
}

function CopyFormula({ latex }: { latex: string }) {
  const [status, setStatus] = useState('')
  useEffect(() => {
    if (!status) return
    const timeout = window.setTimeout(() => setStatus(''), 1600)
    return () => window.clearTimeout(timeout)
  }, [status])
  async function copy() {
    try {
      await navigator.clipboard.writeText(latex)
      setStatus('已复制')
    } catch {
      setStatus('复制失败')
    }
  }
  return <span className="math-copy">
    <button type="button" onClick={() => void copy()} aria-label="复制 LaTeX">{status || '复制 LaTeX'}</button>
    <span className="math-copy-status" aria-live="polite">{status}</span>
  </span>
}

function formula(latex: string, raw: string, display: boolean, key: number): ReactNode {
  const html = renderFormula(latex, display)
  if (!html) return raw
  const contents = <span className="math-rendered" dangerouslySetInnerHTML={{ __html: html }} />
  return display
    ? <span className="math-block" key={key}>{contents}<CopyFormula latex={latex} /></span>
    : <span className="math-inline" key={key}>{contents}</span>
}

export function MathText({ text, literal = false, block = false }: { text: string; literal?: boolean; block?: boolean }) {
  const content = parseMath(text, block).map((piece) => typeof piece === 'string'
    ? literal ? piece : studentText(piece)
    : formula(piece.latex, piece.raw, piece.display, piece.start))
  return <>{content}</>
}
