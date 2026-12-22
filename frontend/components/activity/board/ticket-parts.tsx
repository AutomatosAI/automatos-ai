'use client'

/**
 * The pieces every state of a ticket's viewer is drawn with: a section's label, one labelled fact, the grid of facts
 * and the ticket's times (moved out of board-task-viewer.tsx, PRD-315).
 *
 * PRD-315 2.24: Created is the day the ticket was made and Started is its own fact. A finished run's Duration is from
 * its start to its end; one still going says how long it has run "so far".
 */
import type { ReactNode } from 'react'
import { format, formatDistance, formatDistanceToNow } from 'date-fns'
import { Bot, Calendar, CheckCircle2, Clock, Play, Shield, User } from 'lucide-react'

import { PremiumIcon } from '@/components/shared'
import { PRIORITY_CONFIG, type BoardTask } from '@/types/board'

export function SectionLabel({ children, icon }: { children: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex items-center gap-1.5 mb-2">
      {icon && <span className="text-muted-foreground">{icon}</span>}
      <h4 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">{children}</h4>
    </div>
  )
}

export function MetaItem({ icon, label, children }: { icon: ReactNode; label: string; children: ReactNode }) {
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-1.5 text-muted-foreground">
        {icon}
        <span className="text-[10px] font-medium uppercase tracking-wider">{label}</span>
      </div>
      {children}
    </div>
  )
}

function Fact({ icon, label, value }: { icon: ReactNode; label: string; value: string }) {
  return (
    <MetaItem icon={icon} label={label}>
      <span className="text-sm font-medium">{value}</span>
    </MetaItem>
  )
}

const ICON = 'w-3.5 h-3.5'

const dayOf = (iso: string) => format(new Date(iso), 'MMM d, yyyy')
const timeOf = (iso: string) => format(new Date(iso), 'MMM d, HH:mm')

/** How long a run that is still going has taken: "12 minutes so far". */
export function runSoFar(startedAt: string): string {
  return `${formatDistanceToNow(new Date(startedAt))} so far`
}

/**
 * How long the run took, start to finish; null while either end is unknown, or when the finish is an earlier run's
 * (before this start).
 */
export function runDuration(task: Pick<BoardTask, 'started_at' | 'completed_at'>): string | null {
  if (!task.started_at || !task.completed_at) return null
  const start = new Date(task.started_at)
  const end = new Date(task.completed_at)
  return end.getTime() >= start.getTime() ? formatDistance(end, start) : null
}

function CreatedAndStarted({ task }: { task: BoardTask }) {
  return (
    <>
      {task.created_at && <Fact icon={<Calendar className={ICON} />} label="Created" value={dayOf(task.created_at)} />}
      {task.started_at && <Fact icon={<Play className={ICON} />} label="Started" value={timeOf(task.started_at)} />}
    </>
  )
}

/** A finished ticket's times: created, started, completed, and how long the run took. */
export function TicketTimes({ task }: { task: BoardTask }) {
  const duration = runDuration(task)
  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-4" data-testid="ticket-times">
      <CreatedAndStarted task={task} />
      {task.completed_at && <Fact icon={<CheckCircle2 className={ICON} />} label="Completed" value={timeOf(task.completed_at)} />}
      {duration && <Fact icon={<Clock className={ICON} />} label="Duration" value={duration} />}
    </div>
  )
}

/** Who has the ticket, how urgent it is, how it is checked, and its dates: a ticket waiting or running. */
export function MetadataGrid({ task }: { task: BoardTask }) {
  const priorityConf = PRIORITY_CONFIG[task.priority]
  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-4" data-testid="ticket-facts">
      <MetaItem icon={<User className={ICON} />} label="Assignee">
        {task.assignee ? (
          <div className="flex items-center gap-1.5">
            {task.assignee.agent_icon ? (
              <PremiumIcon name={task.assignee.agent_icon} size={16} />
            ) : (
              <Bot className="w-4 h-4 text-primary" />
            )}
            <span className="text-sm font-medium">{task.assignee.agent_name}</span>
          </div>
        ) : (
          <span className="text-sm text-muted-foreground">Unassigned</span>
        )}
      </MetaItem>

      <MetaItem icon={<div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: priorityConf.color }} />} label="Priority">
        <span className="text-sm font-medium capitalize">{task.priority}</span>
      </MetaItem>

      <MetaItem icon={<Shield className={ICON} />} label="Review Mode">
        {/* PRD-252 R3: llm has no reviewer; such a ticket waits for a person */}
        <span className="text-sm font-medium capitalize">{task.review_mode === 'llm' ? 'human' : task.review_mode}</span>
      </MetaItem>

      {task.due_date && <Fact icon={<Calendar className={ICON} />} label="Due Date" value={dayOf(task.due_date)} />}
      <CreatedAndStarted task={task} />
    </div>
  )
}
