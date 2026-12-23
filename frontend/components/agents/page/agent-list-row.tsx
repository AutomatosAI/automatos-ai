'use client'

/**
 * PRD-291 §4.2 — one row of the agent list: icon, name, job title, a pin mark when pinned to Chat, and the
 * status as a dot with its word (Error in the destructive colour). The open agent's row is marked
 * (`aria-current="page"`) and scrolled into view.
 */
import { useEffect, useRef } from 'react'
import Link from 'next/link'
import { Pin } from 'lucide-react'

import { PremiumIcon } from '@/components/shared'
import { agentHref } from '@/lib/agents/agent-address'
import { cn } from '@/lib/utils'
import { PINNED_MARK } from './agent-page-copy'
import type { AgentListRow } from './agent-list-model'
import { STATUS_DOT_CLASS, STATUS_TEXT_CLASS } from './cannot-run-model'

const ROW_ICON_SIZE = 20

export interface AgentListRowViewProps {
  readonly row: AgentListRow
  readonly open: boolean
  /** Called after the row is pressed (the switcher closes itself). */
  readonly onOpen?: () => void
}

export function AgentListRowView({ row, open, onOpen }: AgentListRowViewProps) {
  const ref = useRef<HTMLAnchorElement>(null)
  useEffect(() => {
    if (open) ref.current?.scrollIntoView?.({ block: 'nearest' })
  }, [open])
  const { agent, status, pinned } = row
  return (
    <Link
      ref={ref}
      href={agentHref(agent.id)}
      aria-current={open ? 'page' : undefined}
      data-testid="agent-list-row"
      data-agent={agent.id}
      onClick={onOpen}
      className={cn(
        'flex items-center gap-2.5 rounded-lg border px-2.5 py-2 text-foreground no-underline transition-colors',
        'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
        open ? 'border-border bg-secondary' : 'border-transparent hover:bg-secondary/50',
      )}
    >
      <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-muted" aria-hidden="true">
        <PremiumIcon name={agent.premium_icon} size={ROW_ICON_SIZE} />
      </span>
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className={cn('flex items-center gap-1 truncate text-sm', open ? 'font-semibold' : 'font-medium')}>
          <span className="truncate">{agent.name}</span>
          {pinned && <Pin className="h-3 w-3 shrink-0 text-muted-foreground" role="img" aria-label={PINNED_MARK} />}
        </span>
        {agent.job_title && <span className="truncate text-xs text-muted-foreground">{agent.job_title}</span>}
      </span>
      <span className={cn('inline-flex shrink-0 items-center gap-1.5 text-xs', STATUS_TEXT_CLASS[status.tone])} data-testid="agent-list-status">
        <span className={cn('h-[7px] w-[7px] rounded-full', STATUS_DOT_CLASS[status.tone])} aria-hidden="true" />
        {status.word}
      </span>
    </Link>
  )
}
