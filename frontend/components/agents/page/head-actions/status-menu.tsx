'use client'

/**
 * PRD-291 §4.2, D9 — the status pill an editor presses: the status word with its dot, which opens a short
 * list of the two choices, Active and Paused. Error is shown on the pill when the agent cannot run and is
 * never offered. Esc or a press outside closes the list.
 */
import { useEffect, useRef, useState } from 'react'
import { Check, ChevronDown, Loader2 } from 'lucide-react'

import { cn } from '@/lib/utils'
import { STATUS_DOT_CLASS } from '../cannot-run-model'
import type { AgentStatusView } from '../cannot-run-model'
import { STATUS_LIST_LABEL, STATUS_WORDS, statusButtonLabel } from './head-actions-copy'
import { STATUS_CHOICES } from './status-model'
import type { StatusChoice } from './status-model'

const CHOICE_DOT: Readonly<Record<StatusChoice, string>> = {
  active: STATUS_DOT_CLASS.active,
  paused: STATUS_DOT_CLASS.paused,
}

function useCloseOnOutside(open: boolean, close: () => void) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return undefined
    const onDown = (event: MouseEvent) => {
      if (ref.current && !ref.current.contains(event.target as Node)) close()
    }
    document.addEventListener('mousedown', onDown)
    return () => document.removeEventListener('mousedown', onDown)
  }, [open, close])
  return ref
}

export interface StatusMenuProps {
  readonly status: AgentStatusView
  /** The choice the stored status reads as (D9). */
  readonly current: StatusChoice
  readonly busy: boolean
  onChoose(choice: StatusChoice): void
}

export function StatusMenu({ status, current, busy, onChoose }: StatusMenuProps) {
  const [open, setOpen] = useState(false)
  const ref = useCloseOnOutside(open, () => setOpen(false))
  useEffect(() => {
    const el = ref.current
    if (!el || !open) return
    const onKeyDown = (event: KeyboardEvent) => { if (event.key === 'Escape') setOpen(false) }
    el.addEventListener('keydown', onKeyDown)
    return () => el.removeEventListener('keydown', onKeyDown)
  }, [open, ref])
  const pick = (choice: StatusChoice) => {
    setOpen(false)
    onChoose(choice)
  }
  return (
    <div ref={ref} className="relative">
      <button type="button" data-testid="agent-status-control" aria-haspopup="listbox" aria-expanded={open}
        aria-label={statusButtonLabel(status.word)} disabled={busy} onClick={() => setOpen((was) => !was)}
        className={cn('inline-flex h-7 items-center gap-1.5 rounded-full border border-border bg-secondary pl-2.5 pr-2 text-xs font-medium disabled:opacity-60',
          status.tone === 'error' ? 'text-destructive' : 'text-foreground')}>
        <span className={cn('h-[7px] w-[7px] rounded-full', STATUS_DOT_CLASS[status.tone])} aria-hidden="true" />
        {status.word}
        {busy
          ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
          : <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />}
      </button>
      {open && (
        <ul role="listbox" aria-label={STATUS_LIST_LABEL} data-testid="agent-status-options"
          className="absolute left-0 top-full z-30 mt-1.5 min-w-[160px] rounded-lg border border-border bg-popover p-1 shadow-lg">
          {STATUS_CHOICES.map((choice) => (
            <li key={choice} role="option" aria-selected={choice === current}>
              <button type="button" onClick={() => pick(choice)}
                className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-sm text-foreground hover:bg-muted focus-visible:bg-muted">
                <span className={cn('h-[7px] w-[7px] rounded-full', CHOICE_DOT[choice])} aria-hidden="true" />
                <span className="flex-1">{STATUS_WORDS[choice]}</span>
                {choice === current && <Check className="h-3.5 w-3.5" aria-hidden="true" />}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
