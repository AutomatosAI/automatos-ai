'use client'

/**
 * PRD-300 §5.13 (US-211, US-213, US-214) — the box a manager describes a dashboard in, in the design's two forms: the
 * full box on the Dashboards page ("What do you want to see?", Build, the line of connected apps under it) and the
 * slim box under a draft's band or a dashboard's bar ("What should change?", Send). Enter sends, Shift and Enter
 * starts a new line. While Auto works the box holds the sentence and its button is Stop, which ends the turn.
 *
 * The sentence is the page's own state (`sentence`, `onSentence`), so it stays in the box while the turn runs and
 * after a turn that failed.
 */
import { useId, type KeyboardEvent, type ReactNode } from 'react'
import { CornerDownLeft, Square } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { BAR_BUTTON, BAR_ICON } from '@/components/dashboards/open/bar-button'
import { STOP } from '@/lib/dashboards/labels'
import { cn } from '@/lib/utils'

export interface DescribeBoxProps {
  readonly slim?: boolean
  readonly label: string
  readonly placeholder: string
  /** The button's word: "Build" or "Send". */
  readonly action: string
  readonly running: boolean
  readonly sentence: string
  readonly onSentence: (sentence: string) => void
  readonly onSend: (sentence: string) => void
  readonly onStop: () => void
  /** The line under the full box. */
  readonly foot?: ReactNode
}

const ENTER = 'Enter'
const FIELD =
  'flex min-w-0 flex-1 gap-2.5 rounded-lg border border-input bg-card focus-within:border-ring focus-within:ring-2 focus-within:ring-ring'
const TEXT =
  'min-h-0 flex-1 resize-none border-0 bg-transparent p-0 shadow-none outline-none placeholder:text-muted-foreground read-only:text-foreground'

function SendOrStop({ action, running, ready, onSend, onStop }: {
  action: string
  running: boolean
  ready: boolean
  onSend: () => void
  onStop: () => void
}) {
  if (running) {
    return (
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onStop}>
        <Square aria-hidden className={BAR_ICON} />
        {STOP}
      </Button>
    )
  }
  return (
    <Button type="button" size="sm" className={BAR_BUTTON} onClick={onSend} disabled={!ready}>
      <CornerDownLeft aria-hidden className={BAR_ICON} />
      {action}
    </Button>
  )
}

export function DescribeBox(props: DescribeBoxProps) {
  const { slim = false, label, placeholder, action, running, sentence, onSentence, onSend, onStop, foot } = props
  const id = useId()
  const ready = sentence.trim() !== ''
  const send = () => {
    if (!running && ready) onSend(sentence.trim())
  }
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== ENTER || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    send()
  }
  return (
    <div
      className={cn(
        'flex rounded-xl border border-border bg-card',
        slim ? 'flex-row items-center gap-3 py-2 pl-3.5 pr-2' : 'flex-col gap-2.5 px-3.5 pb-3 pt-3.5',
      )}
      data-testid={slim ? 'slim-box' : 'describe-box'}
    >
      <label htmlFor={id} className={slim ? 'whitespace-nowrap text-[12.5px] font-semibold' : 'font-serif text-[19px] font-medium'}>
        {label}
      </label>
      <div className={cn(FIELD, slim ? 'min-h-9 items-center py-[5px] pl-2.5 pr-1.5' : 'min-h-[52px] items-end py-2.5 pl-3 pr-2.5')}>
        <textarea
          id={id}
          rows={1}
          value={sentence}
          readOnly={running}
          placeholder={placeholder}
          onChange={(event) => onSentence(event.target.value)}
          onKeyDown={onKeyDown}
          className={cn(TEXT, slim ? 'text-[13.5px]' : 'pb-[3px] text-[14.5px] leading-[1.45]')}
        />
        <SendOrStop action={action} running={running} ready={ready} onSend={send} onStop={onStop} />
      </div>
      {foot !== undefined && !slim && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[12px] text-muted-foreground">{foot}</div>
      )}
    </div>
  )
}
