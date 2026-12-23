'use client'

/**
 * PRD-316 §4 — the changes on a ticket, inside the ticket, and the way to ask for one. A workspace with no Executor
 * connected and no change on this ticket sees nothing here.
 */
import { useEffect, useRef, useState } from 'react'
import { FileDiff, Plus } from 'lucide-react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { useChangeOptions, useTicketChanges } from '@/hooks/use-changes'
import { cn } from '@/lib/utils'

import { AskChangeDialog } from './ask-change-dialog'
import { ChangeCard } from './change-card'
import { ASK_FOR_A_CHANGE, CHANGES_HEADING, LIST_FAILED } from './words'

interface TicketChangesProps {
  readonly taskId: string
  /** The approval card a link named: its change opens and is scrolled to. */
  readonly focusGrantId?: number | null
}

export function TicketChanges({ taskId, focusGrantId }: TicketChangesProps) {
  const task = Number(taskId)
  const { data: options } = useChangeOptions()
  const { data: changes = [], isError } = useTicketChanges(task, (options?.executors.length ?? 0) > 0)
  const canAct = useCanAct()
  const [asking, setAsking] = useState(false)
  const focused = useRef<HTMLDivElement | null>(null)
  const executors = (options?.executors ?? []).filter((executor) => executor.templates.length > 0)
  const canAsk = canAct && executors.length > 0

  useEffect(() => {
    focused.current?.scrollIntoView?.({ block: 'nearest' })
  }, [focusGrantId, changes.length])

  if (changes.length === 0 && !canAsk && !isError) return null
  return (
    <section className="mb-6 space-y-2" aria-label={CHANGES_HEADING} data-testid="ticket-changes">
      <div className="flex items-center gap-1.5 text-muted-foreground">
        <FileDiff className="h-3 w-3" />
        <h4 className="text-xs font-semibold uppercase tracking-wider">{CHANGES_HEADING}</h4>
        {canAsk && (
          <Button size="sm" variant="ghost" className="ml-auto h-7 px-2 text-xs" onClick={() => setAsking(true)}>
            <Plus className="mr-1 h-3 w-3" /> {ASK_FOR_A_CHANGE}
          </Button>
        )}
      </div>
      {isError && <p className="m-0 text-sm text-muted-foreground">{LIST_FAILED}</p>}
      {changes.map((change) => {
        const named = focusGrantId != null && change.approval_grant_id === focusGrantId
        return (
          <div key={change.id} ref={named ? focused : undefined} data-focused={named || undefined} className={cn('rounded', named && 'ring-2 ring-warning/60')}>
            <ChangeCard change={change} opened={named} />
          </div>
        )
      })}
      {canAsk && asking && <AskChangeDialog taskId={task} executors={executors} onClose={() => setAsking(false)} />}
    </section>
  )
}
