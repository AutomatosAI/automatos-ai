'use client'

/**
 * PRD-300 D24 (editing in place) — a part's title while the dashboard is edited (a tile's label, a section's title, a
 * heading's words), drawn as the part draws it and changed by clicking it: the title becomes a field holding its
 * words; Enter, or leaving the field, keeps what was typed, and Escape keeps the title as it was. What is kept is one
 * of Data's edits on the copy (./in-place-model.ts `titleEditOf`); a refusal (a label of more than 60 characters, a
 * title that shows nothing) is said on the part, and the title stays as it was.
 */
import { useRef, useState, type KeyboardEvent } from 'react'

import { Input } from '@/components/ui/input'
import type { TitleSlot } from '@/components/dashboards/tiles/part-editing'
import { componentOf } from '@/lib/dashboards/document'
import { CHANGE_TITLE_HINT } from '@/lib/dashboards/labels-in-place'

import { useInPlace } from './in-place-context'
import { titleEditOf } from './in-place-model'

const ENTER = 'Enter'
const ESCAPE = 'Escape'
const TITLE_BUTTON =
  'max-w-full cursor-text rounded-sm text-left underline-offset-4 hover:underline hover:decoration-dashed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

interface TitleFieldProps {
  readonly words: string
  readonly label: string
  readonly max: number
  /** The words typed, or null when the title stays as it was. */
  readonly onDone: (typed: string | null) => void
}

function TitleField({ words, label, max, onDone }: TitleFieldProps) {
  const [text, setText] = useState(words)
  // Enter and Escape close the field, and closing it leaves it: only the first ending counts.
  const ended = useRef(false)
  const end = (typed: string | null) => {
    if (ended.current) return
    ended.current = true
    onDone(typed)
  }
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== ENTER && event.key !== ESCAPE) return
    event.preventDefault()
    event.stopPropagation()
    end(event.key === ENTER ? text : null)
  }
  return (
    <Input autoFocus aria-label={label} value={text} maxLength={max} className="h-8 rounded-md font-sans text-[13px] font-normal"
      onChange={(event) => setText(event.target.value)} onKeyDown={onKeyDown} onBlur={() => end(text)} />
  )
}

export function InlineTitle({ id, words, className, level, headingId }: TitleSlot) {
  const editing = useInPlace()
  const [open, setOpen] = useState(false)
  const component = editing === null ? undefined : componentOf(editing.message, id)
  const spec = component === undefined ? null : titleEditOf(component)
  const Heading = level === 2 ? 'h2' : 'h3'
  if (editing === null || spec === null) {
    return <Heading id={headingId} className={className}>{words}</Heading>
  }
  const done = (typed: string | null) => {
    setOpen(false)
    if (typed !== null && typed !== words) editing.apply(spec.edit(typed), id)
  }
  return (
    <Heading id={headingId} className={className}>
      {open ? (
        <TitleField words={words} label={spec.label} max={spec.max} onDone={done} />
      ) : (
        <button type="button" className={TITLE_BUTTON} title={CHANGE_TITLE_HINT} onClick={() => setOpen(true)}>
          {words}
        </button>
      )}
    </Heading>
  )
}
