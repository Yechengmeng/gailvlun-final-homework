import { useId, useLayoutEffect, useRef, useState, type ClipboardEvent, type DragEvent, type ReactNode } from 'react'

const imageLimit = 2_800_000
const imageTypes = '.png,.jpg,.jpeg,image/png,image/jpeg'

async function readPhoto(file: File) {
  if (4 * Math.ceil(file.size / 3) + 'data:image/jpeg;base64,'.length > imageLimit) {
    throw new Error('图片过大。请选择约 2 MB 以内的 PNG 或 JPEG 图片。')
  }
  const bytes = new Uint8Array(await file.slice(0, 8).arrayBuffer())
  const png = [137, 80, 78, 71, 13, 10, 26, 10].every((byte, index) => bytes[index] === byte)
  const jpeg = [255, 216, 255].every((byte, index) => bytes[index] === byte)
  if (!png && !jpeg) throw new Error('请选择有效的 PNG 或 JPEG 图片。')
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string' && reader.result.length <= imageLimit) resolve(reader.result)
      else reject(new Error('图片无法读取或超过大小限制。'))
    }
    reader.onerror = () => reject(new Error('图片无法读取。'))
    reader.readAsDataURL(file.slice(0, file.size, png ? 'image/png' : 'image/jpeg'))
  })
}

type ImageInputProps = {
  label?: string
  buttonLabel?: string
  disabled?: boolean
  onImage: (payload: { image_data_url: string }, name: string) => void
  onError: (message: string) => void
  onReading?: (reading: boolean) => void
  className?: string
  heading?: ReactNode
  children?: ReactNode
  revision?: number
}

export function ImageInput({
  label, buttonLabel = '上传图片', disabled, onImage, onError, onReading, className, heading, children, revision,
}: ImageInputProps) {
  const picker = useRef<HTMLInputElement>(null)
  const version = useRef(0)
  const helpId = useId()
  const [dragging, setDragging] = useState(false)
  useLayoutEffect(() => () => { version.current += 1 }, [revision])

  async function accept(file?: File | null) {
    if (disabled || !file) return
    const id = ++version.current
    onReading?.(true)
    try {
      const image_data_url = await readPhoto(file)
      if (id === version.current) onImage({ image_data_url }, file.name || '剪贴板图片')
    } catch (reason) {
      if (id === version.current) onError(reason instanceof Error ? reason.message : '图片读取失败。')
    } finally {
      if (id === version.current) onReading?.(false)
    }
  }

  function paste(event: ClipboardEvent<HTMLDivElement>) {
    if (disabled) return
    const image = Array.from(event.clipboardData.files).find((file) => file.type.startsWith('image/')) ??
      Array.from(event.clipboardData.items).find((item) => item.kind === 'file' && item.type.startsWith('image/'))?.getAsFile()
    if (!image) return
    event.preventDefault()
    void accept(image)
  }

  function dragOver(event: DragEvent<HTMLDivElement>) {
    if (!event.dataTransfer.types.includes('Files')) return
    event.preventDefault()
    event.dataTransfer.dropEffect = disabled ? 'none' : 'copy'
    if (!disabled) setDragging(true)
  }

  return <div className={['image-input', dragging && 'is-dragging', className].filter(Boolean).join(' ')}
    role="group" aria-label={label ?? buttonLabel} tabIndex={disabled ? undefined : 0}
    onPaste={paste} onDragOver={dragOver}
    onDragLeave={(event) => {
      const next = event.relatedTarget
      if (!(next instanceof Node) || !event.currentTarget.contains(next)) setDragging(false)
    }}
    onDrop={(event) => {
      if (!event.dataTransfer.files.length) return
      event.preventDefault()
      setDragging(false)
      void accept(event.dataTransfer.files[0])
    }}>
    <div className="image-input-head">
      {heading}
      <div className="image-input-action">
        <button className="image-input-button" type="button" disabled={disabled} aria-describedby={disabled ? undefined : helpId}
          onClick={() => picker.current?.click()}>{buttonLabel}</button>
        {!disabled && <span id={helpId} className="image-input-hint">拖入或粘贴截图</span>}
        <input ref={picker} hidden disabled={disabled} type="file" accept={imageTypes} onChange={(event) => {
          void accept(event.currentTarget.files?.[0])
          event.currentTarget.value = ''
        }} />
      </div>
    </div>
    {children}
  </div>
}
