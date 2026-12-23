'use client'

/**
 * A blocked ticket, in its viewer (moved out of board-task-viewer.tsx, PRD-315).
 *
 * PRD-315 7.3: one held for an approval offered Approve, Move to In Progress and Run Now side by side, and all three
 * approve it. Approve is its one button; the two others are under "Other ways", each doing what it did and saying so.
 * A ticket blocked for another reason has nothing to approve, so Move to In Progress and Run Now stay where they were.
 */
import Link from 'next/link'
import { ChevronDown } from 'lucide-react'
import { toast } from 'sonner'

import { useCanAct } from '@/components/command-center/use-can-act'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { useGrantApproval } from '@/hooks/use-approval-grants'
import { useRunTask } from '@/hooks/use-board-tasks'
import { sectionHref } from '@/lib/command-center/sections'
import { APPROVE } from '@/lib/governance/approval-words'
import { refusedClickLine } from '@/lib/grant-outcome'
import type { BoardTask } from '@/types/board'
import { blockedLine } from './blocked-reason'
import { SectionLabel } from './ticket-parts'
import { SessionBlock } from './ticket-session'
import { stageReason } from './ticket-stage'

const MOVE = 'Move to In Progress'
const RUN_NOW = 'Run Now'
const APPROVED = 'Approved. The ticket goes back to the queue and starts on its own.'

/** Whether the ticket is blocked until a person approves it: its viewer then has Approve, and no Run Now of its own. */
export function waitsForApproval(task: Pick<BoardTask, 'status' | 'blocked_reason'>): boolean {
  return task.status === 'blocked' && blockedLine(task.blocked_reason).grantId !== null
}

function OtherWay({ name, says, disabled, onSelect }: { name: string; says: string; disabled?: boolean; onSelect: () => void }) {
  return (
    <DropdownMenuItem disabled={disabled} onSelect={onSelect} className={`flex-col items-start gap-0.5 ${TOUCH_TARGET}`}>
      <span>{name}</span>
      <span className="text-xs text-muted-foreground">{says}</span>
    </DropdownMenuItem>
  )
}

/** The two other ways to let the ticket run, each as it always worked. */
function OtherWays({ task, onMove }: { task: BoardTask; onMove: () => void }) {
  const runTask = useRunTask()
  const agent = task.assignee?.agent_name
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button size="sm" variant="outline" className={TOUCH_TARGET}>
          Other ways <ChevronDown className="ml-1.5 h-3.5 w-3.5" aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="max-w-[min(20rem,calc(100vw-2rem))]">
        <OtherWay
          name={MOVE}
          says="Puts the card in In Progress and starts it there. Counts as your approval."
          onSelect={onMove}
        />
        <OtherWay
          name={RUN_NOW}
          says={agent ? `Gives it to ${agent} straight away. Counts as your approval.` : 'Assign an agent first.'}
          disabled={!task.assignee || runTask.isLoading}
          onSelect={() => runTask.mutate({ taskId: task.id })}
        />
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

function ApproveBlocked({ grantId }: { grantId: number }) {
  const grantApproval = useGrantApproval()
  return (
    <Button
      size="sm"
      className={TOUCH_TARGET}
      disabled={grantApproval.isLoading}
      onClick={() => grantApproval.mutate(grantId, {
        onSuccess: () => toast.success(APPROVED),
        onError: (err) => toast.error(refusedClickLine(err, 'Could not approve the ticket')),
      })}
    >
      {grantApproval.isLoading ? 'Approving…' : APPROVE}
    </Button>
  )
}

/** What the person can do from the banner. PRD-292 §4.10: a viewer reads the panel and gets the link alone. */
function BlockedActions({ task, grantId, onMove }: { task: BoardTask; grantId: number | null; onMove: () => void }) {
  const canAct = useCanAct()
  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        {canAct && grantId !== null && (
          <>
            <ApproveBlocked grantId={grantId} />
            <OtherWays task={task} onMove={onMove} />
          </>
        )}
        {canAct && grantId === null && (
          <Button size="sm" variant="outline" onClick={onMove}>{MOVE}</Button>
        )}
        <Link href={sectionHref('governance')} className="text-xs text-muted-foreground hover:text-foreground">
          Open Command Center → Governance
        </Link>
      </div>
      {canAct && grantId === null && (
        <p className="text-xs text-muted-foreground">
          Moving the ticket to In Progress or pressing Run Now starts it, and counts as your approval too.
        </p>
      )}
    </>
  )
}

export function BlockedContent({ task, onStatusChange }: { task: BoardTask; onStatusChange: (status: string) => void }) {
  const canAct = useCanAct()
  const { grantId, line } = blockedLine(task.blocked_reason)  // PRD-268 US-C20b: the rule, in words
  const reason = stageReason(task)  // PRD-252 R3: what it waits for, in words
  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-[hsl(var(--warning))]/40 bg-[hsl(var(--warning))]/10 p-4 space-y-3" data-testid="blocked-banner">
        <p className="text-sm font-medium">
          <span className="mr-2 text-[10px] font-semibold uppercase tracking-wider">{reason?.chip}</span>
          {grantId ? (canAct ? 'Waiting for your approval' : 'Waiting for an approval') : reason?.says}
        </p>
        {line && <p className="text-xs text-muted-foreground" data-testid="blocked-line">{line}</p>}
        <BlockedActions task={task} grantId={grantId} onMove={() => onStatusChange('in_progress')} />
      </div>
      {task.description && (
        <div>
          <SectionLabel>Description</SectionLabel>
          <div className="glass-card rounded-lg p-4 text-sm whitespace-pre-wrap">{task.description}</div>
        </div>
      )}
      <SessionBlock task={task} />
    </div>
  )
}
