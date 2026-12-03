'use client'

/**
 * PRD-291 §4.8 — what a card and a list row say about an agent besides its name: the status as a dot with
 * the page's word (Active, Paused, Error), the pin mark when it is pinned to Chat, and the subtitle, which
 * leads with why the agent cannot run, as the Roster's subtitle always has.
 */
import { Pin } from 'lucide-react'

import { cn } from '@/lib/utils'
import { STATUS_DOT_CLASS, STATUS_TEXT_CLASS } from '../page/cannot-run-model'
import type { AgentStatusView } from '../page/cannot-run-model'
import { PINNED_MARK } from './roster-copy'
import { reasonLine, roleLine } from './roster-model'
import type { RosterEntry } from './roster-model'

export function RosterStatus({ status }: { readonly status: AgentStatusView }) {
  return (
    <span
      data-testid="roster-status"
      className={cn(
        'inline-flex h-[22px] shrink-0 items-center gap-1.5 rounded-full border border-border px-2 text-xs',
        STATUS_TEXT_CLASS[status.tone],
      )}
    >
      <span className={cn('h-[7px] w-[7px] rounded-full', STATUS_DOT_CLASS[status.tone])} aria-hidden="true" />
      {status.word}
    </span>
  )
}

export function PinMark() {
  return (
    <Pin
      className="h-3.5 w-3.5 shrink-0 text-muted-foreground"
      role="img"
      aria-label={PINNED_MARK}
      data-testid="roster-pin"
    />
  )
}

/** "<reason> · Finance · Accounts payable clerk", the reason in the destructive colour. */
export function RosterSubtitle({ entry, className }: { readonly entry: RosterEntry; readonly className?: string }) {
  const reason = reasonLine(entry)
  return (
    <span className={cn('truncate', className)}>
      {reason && (
        <>
          <span className="text-destructive" data-testid="roster-reason">{reason}</span>
          {' · '}
        </>
      )}
      {roleLine(entry.agent)}
    </span>
  )
}
