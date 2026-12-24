'use client'

/**
 * A ticket in review, in its viewer (moved out of board-task-viewer.tsx, PRD-315).
 *
 * PRD-315 7.2: Approve and Reject sat under the result, the task and the session, below what fits on a screen.
 * `ReviewContent` is what a person reads, the result first and what it was asked to do folded; `ReviewFoot` is what
 * they decide with, and the viewer draws it under the part that scrolls, so it is on screen when the ticket opens.
 */
import { formatDistanceToNow } from 'date-fns'
import { Clock, FileText } from 'lucide-react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import { useCardState } from '@/components/shared/fold/use-card-state'
import type { BoardTask } from '@/types/board'
import { AwaitedResult, awaitsResult } from './awaited-result'
import { MissionVerdict } from './mission-verdict'
import { ReviewVerdict } from './review-verdict'
import { reviewReason } from './session-denials'
import { TaskDeliverablesPanel } from './task-deliverables-panel'
import { isMissionTicket } from './ticket-actions'
import { SectionLabel, TicketTimes } from './ticket-parts'
import { NotesSection, SessionDetails, hasSession, sessionName, sessionState } from './ticket-session'
import { stageReason } from './ticket-stage'

const FOLDS = ['task', 'session'] as const
/** Where the two folds' state is kept in this browser: it is the same for every ticket. */
const KEPT_AS = 'command-center.ticket'

/** Why the ticket is in review, and when its run ended. */
function ReviewBanner({ task }: { readonly task: BoardTask }) {
  const reason = stageReason(task)  // PRD-252 R3: why it is in review
  return (
    <div className="flex items-center gap-3 px-4 py-3 rounded-lg bg-[hsl(var(--warning))]/10 border border-[hsl(var(--warning))]/20" data-testid="review-banner">
      <Clock className="w-5 h-5 text-[hsl(var(--warning))] shrink-0" />
      <div className="flex-1">
        <p className="text-sm font-medium text-[hsl(var(--warning))]">{reason?.stage ?? 'Awaiting Review'}</p>
        {reason && <p className="text-xs mt-0.5">{reason.says}</p>}
        {task.completed_at && (
          <p className="text-xs text-muted-foreground mt-0.5">
            Completed {formatDistanceToNow(new Date(task.completed_at), { addSuffix: true })}
          </p>
        )}
      </div>
    </div>
  )
}

/** The agent's result: what the person is asked to judge. */
function AgentResult({ task }: { readonly task: BoardTask }) {
  if (awaitsResult(task)) return <AwaitedResult task={task} />
  if (!task.result) {
    return (
      <div className="glass-card rounded-lg p-5 text-center text-muted-foreground">
        <FileText className="w-8 h-8 mx-auto mb-2 opacity-50" />
        <p className="text-sm">No result data available yet.</p>
        <p className="text-xs mt-1">The agent may still be processing or the result was empty.</p>
      </div>
    )
  }
  return (
    <div>
      <SectionLabel icon={<FileText className="w-3 h-3" />}>Agent Result</SectionLabel>
      <div className="glass-card rounded-lg p-5 text-sm whitespace-pre-wrap max-h-[500px] overflow-y-auto leading-relaxed">
        {String(task.result)}
      </div>
    </div>
  )
}

/** What it was asked to do and how its session went: folded, each with a line that says what is inside. */
function FoldedDetails({ task }: { readonly task: BoardTask }) {
  const cards = useCardState(FOLDS, 'closed', KEPT_AS)
  const ref = task.runtime_ref
  return (
    <>
      {task.description && (
        <SettingsCard
          title="What it was asked to do"
          summary={<span className="line-clamp-1 text-muted-foreground">{task.description}</span>}
          testId="original-task"
          {...cards.bind('task')}
        >
          <p className="m-0 whitespace-pre-wrap py-2 text-sm leading-relaxed text-muted-foreground">{task.description}</p>
        </SettingsCard>
      )}
      {hasSession(task) && (
        <SettingsCard title={sessionName(ref)} summary={reviewReason(ref) ?? sessionState(ref)} testId="session-details" {...cards.bind('session')}>
          <div className="py-2"><SessionDetails task={task} /></div>
        </SettingsCard>
      )}
    </>
  )
}

export function ReviewContent({ task }: { readonly task: BoardTask }) {
  return (
    <div className="space-y-6">
      <ReviewBanner task={task} />
      <AgentResult task={task} />
      <TaskDeliverablesPanel taskId={task.id} />
      {!hasSession(task) && <NotesSection task={task} />}
      <FoldedDetails task={task} />
      <TicketTimes task={task} />
    </div>
  )
}

export interface ReviewFootProps {
  readonly task: BoardTask
  readonly onDecided: () => void
}

/**
 * The decision, under the part of the viewer that scrolls. The box a reason is typed in is here too, above its buttons,
 * so neither covers the other; on a short screen the foot takes at most half of it, and scrolls. Nothing for a viewer
 * (PRD-292 §4.10).
 *
 * PRD-252 R2: Reject with the owner's words, or Approve. D6: a mission's plan is decided with the mission's own
 * buttons, and a step is its mission's to check; F242: except a step the owner asked to check.
 */
export function ReviewFoot({ task, onDecided }: ReviewFootProps) {
  const canAct = useCanAct()
  const missionDecides = isMissionTicket(task) && task.review_reason !== 'asked'
  if (!canAct) return null
  return (
    <div className="max-h-[50vh] shrink-0 overflow-y-auto border-t border-border/30 px-6 py-3" data-testid="ticket-foot">
      {missionDecides
        ? <MissionVerdict task={task} onDecided={onDecided} />
        : <ReviewVerdict task={task} onDecided={onDecided} />}
    </div>
  )
}
