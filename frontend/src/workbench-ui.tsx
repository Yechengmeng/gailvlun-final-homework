import { createContext, useContext, useLayoutEffect, useRef, type CSSProperties, type KeyboardEvent } from 'react'

export type Theme = 'dark' | 'light'
export const ThemeContext = createContext<Theme>('dark')
export const useTheme = () => useContext(ThemeContext)

export function ThinkingOrb({ size = 18, busy = false, muted = false }: { size?: number; busy?: boolean; muted?: boolean }) {
  return <span className={`thinking-orb${busy ? ' is-busy' : ''}${muted ? ' is-muted' : ''}`}
    style={{ width: size, height: size }} aria-hidden="true"><span /><span /><span /></span>
}

export function Segmented<T extends string>({ items, value, onChange, label, prefix }: {
  items: readonly { id: T; title: string; disabled?: boolean }[]
  value: T
  onChange: (id: T) => void
  label: string
  prefix: string
}) {
  const track = useRef<HTMLDivElement>(null)
  const thumb = useRef<HTMLSpanElement>(null)
  const active = useRef<HTMLButtonElement>(null)

  useLayoutEffect(() => {
    const button = active.current
    const indicator = thumb.current
    const container = track.current
    if (!button || !indicator || !container) return
    const measure = () => {
      if (!button.offsetWidth) return
      indicator.style.transform = `translate(${button.offsetLeft}px, ${button.offsetTop}px)`
      indicator.style.width = `${button.offsetWidth}px`
      indicator.style.height = `${button.offsetHeight}px`
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(container)
    observer.observe(button)
    return () => observer.disconnect()
  }, [value])

  function navigate(event: KeyboardEvent<HTMLButtonElement>, id: T) {
    const enabled = items.filter((item) => !item.disabled)
    const index = enabled.findIndex((item) => item.id === id)
    const next = event.key === 'ArrowRight' ? (index + 1) % enabled.length
      : event.key === 'ArrowLeft' ? (index + enabled.length - 1) % enabled.length
        : event.key === 'Home' ? 0 : event.key === 'End' ? enabled.length - 1 : -1
    if (next < 0 || !enabled[next]) return
    event.preventDefault()
    const target = enabled[next].id
    onChange(target)
    document.getElementById(`${prefix}-${target}`)?.focus()
  }

  return <div className="pill-track" role="tablist" aria-label={label} ref={track}>
    <span ref={thumb} className="pill-indicator" aria-hidden="true" />
    {items.map(({ id, title, disabled }) => <button key={id} id={`${prefix}-${id}`} ref={id === value ? active : null}
      className="pill-item" type="button" role="tab" aria-selected={id === value} aria-controls={`${prefix}-panel`}
      tabIndex={id === value ? 0 : -1} disabled={disabled} onClick={() => onChange(id)}
      onKeyDown={(event) => navigate(event, id)}>{title}</button>)}
  </div>
}

export function Splitter({ side, value, min, max, onResize, onReset }: {
  side: 'left' | 'right'; value: number; min: number; max: number
  onResize: (width: number) => void; onReset: () => void
}) {
  const drag = useRef<{ pointer: number; x: number; width: number } | null>(null)
  const direction = side === 'left' ? 1 : -1
  const resize = (width: number) => onResize(Math.max(min, Math.min(max, width)))
  return <div className="splitter" role="separator" tabIndex={0} aria-orientation="vertical"
    aria-label={side === 'left' ? '调整左栏宽度' : '调整右栏宽度'} aria-controls={`${side}-pane`}
    aria-valuenow={Math.round(value)} aria-valuemin={min} aria-valuemax={Math.floor(max)}
    style={{ gridArea: `split-${side}` } as CSSProperties} onDoubleClick={onReset}
    onPointerDown={(event) => {
      if (event.button !== 0) return
      event.preventDefault()
      drag.current = { pointer: event.pointerId, x: event.clientX, width: value }
      event.currentTarget.setPointerCapture(event.pointerId)
      event.currentTarget.dataset.dragging = 'true'
      event.currentTarget.focus({ preventScroll: true })
    }}
    onPointerMove={(event) => {
      if (drag.current?.pointer === event.pointerId) resize(drag.current.width + direction * (event.clientX - drag.current.x))
    }}
    onLostPointerCapture={(event) => {
      drag.current = null
      delete event.currentTarget.dataset.dragging
    }}
    onKeyDown={(event) => {
      const delta = (event.shiftKey ? 32 : 8) * direction
      const width = event.key === 'ArrowRight' ? value + delta : event.key === 'ArrowLeft' ? value - delta
        : event.key === 'Home' ? min : event.key === 'End' ? max : undefined
      if (width === undefined) return
      event.preventDefault()
      resize(width)
    }} />
}
