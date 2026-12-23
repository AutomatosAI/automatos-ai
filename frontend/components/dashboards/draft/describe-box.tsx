'use client'

/**
 * PRD-300 §5.13 (US-211, US-213) — the box a manager describes a new dashboard in, on the Dashboards page at rest:
 * "What do you want to see?", Build, and the line of connected apps under it. Enter sends, Shift and Enter starts a
 * new line. Once sent, the dashboard being described takes the page, with the "Tell Auto" bar (./tell-auto-bar.tsx)
 * for every sentence after: the bar replaced this box's slim form under a draft and a dashboard.
 */
import { useId, type KeyboardEvent, type ReactNode, type RefObject } from 'react'
import { CornerDownLeft } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { BAR_BUTTON, BAR_ICON } from '@/components/dashboards/open/bar-button'

export interface DescribeBoxProps {
  readonly label: string
  readonly placeholder: string
  /** The button's word: "Build". */
  readonly action: string
  readonly sentence: string
  readonly onSentence: (sentence: string) => void
  readonly onSend: (sentence: string) => void
  /** The line under the box. */
  readonly foot?: ReactNode
  /** The field, for a sentence put back in it selected (Undo of a first draft). */
  readonly fieldRef?: RefObject<HTMLTextAreaElement>
}

const ENTER = 'Enter'
const FIELD =
  'flex min-h-[52px] min-w-0 flex-1 items-end gap-2.5 rounded-lg border border-input bg-card py-2.5 pl-3 pr-2.5 focus-within:border-ring focus-within:ring-2 focus-within:ring-ring'
const TEXT =
  'min-h-0 flex-1 resize-none border-0 bg-transparent p-0 pb-[3px] text-[14.5px] leading-[1.45] shadow-none outline-none placeholder:text-muted-foreground'

export function DescribeBox(props: DescribeBoxProps) {
  const { label, placeholder, action, sentence, onSentence, onSend, foot, fieldRef } = props
  const id = useId()
  const ready = sentence.trim() !== ''
  const send = () => {
    if (ready) onSend(sentence.trim())
  }
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== ENTER || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    send()
  }
  return (
    <div className="flex flex-col gap-2.5 rounded-xl border border-border bg-card px-3.5 pb-3 pt-3.5" data-testid="describe-box">
      <label htmlFor={id} className="font-serif text-[19px] font-medium">
        {label}
      </label>
      <div className={FIELD}>
        <textarea
          ref={fieldRef}
          id={id}
          rows={1}
          value={sentence}
          placeholder={placeholder}
          onChange={(event) => onSentence(event.target.value)}
          onKeyDown={onKeyDown}
          className={TEXT}
        />
        <Button type="button" size="sm" className={BAR_BUTTON} onClick={send} disabled={!ready}>
          <CornerDownLeft aria-hidden className={BAR_ICON} />
          {action}
        </Button>
      </div>
      {foot !== undefined && <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[12px] text-muted-foreground">{foot}</div>}
    </div>
  )
}
