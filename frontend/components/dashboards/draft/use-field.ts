'use client'

/**
 * PRD-300, the "Tell Auto" bar (A2, A8) — the bar's field as state: its sentence, and where the focus goes next. Undo
 * puts the sentence back selected; Stop and a failure put it back; Keep and attaching a tile leave the focus in the
 * field. A focus asked for is given after the render that shows the new text.
 */
import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'

export interface Field {
  readonly text: string
  readonly setText: (text: string) => void
  readonly ref: RefObject<HTMLTextAreaElement>
  /** Puts `text` in the field and focuses it, the text selected when `select`. */
  readonly put: (text: string, select?: boolean) => void
  readonly focus: () => void
}

interface FocusAsk {
  readonly count: number
  readonly select: boolean
}

export function useField(): Field {
  const [text, setText] = useState('')
  const [ask, setAsk] = useState<FocusAsk>({ count: 0, select: false })
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const field = ref.current
    if (ask.count === 0 || field === null) return
    field.focus()
    if (ask.select) field.select()
  }, [ask])

  const focus = useCallback(() => setAsk((last) => ({ count: last.count + 1, select: false })), [])
  const put = useCallback((next: string, select = false) => {
    setText(next)
    setAsk((last) => ({ count: last.count + 1, select }))
  }, [])
  return { text, setText, ref, put, focus }
}
