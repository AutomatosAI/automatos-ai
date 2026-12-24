'use client'

import { memo } from 'react'
import { Draggable, type DraggableProvided } from '@hello-pangea/dnd'
import { Bot, AlertCircle, Workflow, ClipboardList, Trash2, RefreshCw, Target, Clock, ShieldAlert, Layers } from 'lucide-react'
import { PremiumIcon } from '@/components/shared'
import { formatDistanceToNow } from 'date-fns'
import type { BoardTask } from '@/types/board'
import { PRIORITY_CONFIG } from '@/types/board'
import { cn } from '@/lib/utils'
import { TicketActionsMenu } from './ticket-actions-menu'
import { PullRequestChip } from './ticket-pull-request'
import { stageReason } from './ticket-stage'
import { runsInSession, ticketKind } from './ticket-kind'
import { RowStatusLabel } from '@/components/proactive/row-status'
import { NO_RETRY, useCanAct } from '@/components/command-center/use-can-act'

interface BoardCardProps {
  task: BoardTask
  index: number
  onOpen: (task: BoardTask) => void
  onDelete?: (taskId: string) => void
  /** The minute now (./use-minute.ts): a new one draws the card again, so its times stay true. */
  minute?: number
}

function SlaIndicator({ deadline }: { deadline: string }) {
  const now = Date.now()
  const sla = new Date(deadline).getTime()
  const remaining = sla - now
  const hoursLeft = remaining / (1000 * 60 * 60)

  if (remaining <= 0) {
    return (
      <span className="flex items-center gap-0.5 text-[10px] text-destructive font-medium">
        <Clock className="w-2.5 h-2.5" />
        Overdue
      </span>
    )
  }

  if (hoursLeft <= 2) {
    return (
      <span className="flex items-center gap-0.5 text-[10px] text-destructive">
        <Clock className="w-2.5 h-2.5" />
        {hoursLeft < 1 ? `${Math.round(hoursLeft * 60)}m` : `${Math.round(hoursLeft)}h`}
      </span>
    )
  }

  if (hoursLeft <= 8) {
    return (
      <span className="flex items-center gap-0.5 text-[10px] text-[hsl(var(--warning))]">
        <Clock className="w-2.5 h-2.5" />
        {Math.round(hoursLeft)}h
      </span>
    )
  }

  return null
}

/** PRD-292 §4.10 (D11): a workspace viewer's card does not drag (the drag library's `isDragDisabled`) and offers no delete.
 * Drawn again only when what it is handed changes, so one changed ticket does not redraw the board. */
export const BoardCard = memo(function BoardCard({ task, index, onOpen, onDelete }: BoardCardProps) {
  const canAct = useCanAct()
  return (
    <Draggable draggableId={task.id} index={index} isDragDisabled={!canAct}>
      {(provided, snapshot) => (
        <BoardCardFace task={task} provided={provided} isDragging={snapshot.isDragging} onOpen={onOpen}
          onDelete={canAct ? onDelete : undefined} canAct={canAct} />
      )}
    </Draggable>
  )
})

interface BoardCardFaceProps extends Omit<BoardCardProps, 'index' | 'minute'> {
  provided: DraggableProvided
  isDragging: boolean
  /** False for a workspace viewer: no grab cursor, no Try again. */
  canAct: boolean
}

/** The card itself; its Draggable hands it the drag props. */
function BoardCardFace({ task, provided, isDragging, onOpen, onDelete, canAct }: BoardCardFaceProps) {
  const priorityConf = PRIORITY_CONFIG[task.priority]
  const isFailed = task.error_message != null && task.status === 'done'
  const isBlocked = task.status === 'blocked'
  const reason = stageReason(task)

  return (
    <div
      ref={provided.innerRef}
      {...provided.draggableProps}
      {...provided.dragHandleProps}
      className={cn(
        'group glass-card card-glow rounded-lg p-3 mb-2 transition-shadow',
        canAct ? 'cursor-grab active:cursor-grabbing' : 'cursor-pointer',
        'border-l-2',
        isDragging && 'shadow-[0_10px_15px_-3px_hsl(var(--primary)/0.1),0_4px_6px_-4px_hsl(var(--primary)/0.1)] ring-1 ring-primary/20',
        isBlocked && 'border-l-destructive bg-destructive/5',
        isFailed && !isBlocked && 'border-l-destructive',
        !isFailed && !isBlocked && `border-l-[${priorityConf.color}]`,
      )}
      style={{
        ...provided.draggableProps.style,
        borderLeftColor: isBlocked ? undefined : isFailed ? undefined : priorityConf.color,
      }}
      onClick={() => onOpen(task)}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        // The card is its own drag handle: @hello-pangea/dnd takes Space (capture on window)
        // to lift and drop it and owns the keyboard mid-drag, so a consumed key is not ours.
        if (isDragging || e.defaultPrevented || e.target !== e.currentTarget) return
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          onOpen(task)
        }
      }}
    >
      <CardTopRow task={task} onDelete={onDelete} />

      {/* Title */}
      <p className="text-sm font-medium line-clamp-2 mb-1">{task.name}</p>
      {/* PRD-252 R3: why it waits in Review or Blocked */}
      {reason && <span className="inline-block mb-1 text-[10px] font-medium uppercase tracking-wider px-1.5 py-0.5 rounded bg-[hsl(var(--warning))]/10 text-[hsl(var(--warning))]" title={reason.says}>{reason.chip}</span>}

      {/* Description */}
      {task.description && (
        <p className="text-xs text-muted-foreground line-clamp-2 mb-2">
          {task.description}
        </p>
      )}

      {/* Blocked reason */}
      {isBlocked && task.blocked_reason && (
        <div className="flex items-center gap-1 mb-2">
          <ShieldAlert className="w-3 h-3 text-destructive shrink-0" />
          <p className="text-[10px] text-destructive line-clamp-1">{task.blocked_reason}</p>
        </div>
      )}

      {/* Progress bar for in-progress tasks */}
      {task.step_progress && task.status === 'in_progress' && <CardStepProgress progress={task.step_progress} />}

      {/* Error indicator */}
      {isFailed && (
        <div className="flex items-center gap-1 mb-2">
          <AlertCircle className="w-3 h-3 text-destructive shrink-0" />
          <p className="text-[10px] text-destructive line-clamp-1">{task.error_message}</p>
        </div>
      )}

      {task.tags.length > 0 && <CardTags tags={task.tags} />}
      <CardFooter task={task} canAct={canAct} />
    </div>
  )
}

/** Type badge, child count, the ticket's actions and delete. */
function CardTopRow({ task, onDelete }: Pick<BoardCardProps, 'task' | 'onDelete'>) {
  return (
    <div className="flex items-center justify-between mb-1">
      <CardKindBadge task={task} />

      <div className="flex items-center gap-1">
        {/* Ticket PR fields: its session opened a pull request */}
        <PullRequestChip pullRequest={task.pull_request} />
        {/* Child count badge */}
        {(task.child_count ?? 0) > 0 && (
          <span className="flex items-center gap-0.5 text-[10px] px-1.5 py-0.5 rounded bg-primary/10 text-primary">
            <Layers className="w-2.5 h-2.5" />
            {task.child_count}
          </span>
        )}

        {/* PRD-252 R7: assign and cancel from the card */}
        <TicketActionsMenu
          task={task}
          className="opacity-60 group-hover:opacity-100 transition-opacity p-0.5 rounded hover:bg-secondary/60"
        />
        {onDelete && (
          <button
            onClick={(e) => {
              e.stopPropagation()
              onDelete(task.id)
            }}
            className="opacity-0 group-hover:opacity-100 transition-opacity p-0.5 rounded hover:bg-destructive/10"
            title="Delete ticket" aria-label="Delete ticket"
          >
            <Trash2 className="w-3 h-3 text-muted-foreground hover:text-destructive" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  )
}

function CardStepProgress({ progress }: { progress: NonNullable<BoardTask['step_progress']> }) {
  const percent = (progress.current / progress.total) * 100
  return (
    <div className="mb-2">
      <div className="flex items-center justify-between text-[10px] text-muted-foreground mb-1">
        <span>Step {progress.current}/{progress.total}</span>
        <span>{Math.round(percent)}%</span>
      </div>
      <div className="h-1 bg-secondary/50 rounded-full overflow-hidden">
        <div className="h-full bg-[hsl(var(--info))] rounded-full transition-all" style={{ width: `${percent}%` }} />
      </div>
    </div>
  )
}

function CardTags({ tags }: { tags: string[] }) {
  return (
    <div className="flex flex-wrap gap-1 mb-2">
      {tags.slice(0, 3).map((tag) => (
        <span key={tag} className="text-[10px] px-1.5 py-0.5 rounded bg-secondary/50 text-muted-foreground">
          {tag}
        </span>
      ))}
      {tags.length > 3 && <span className="text-[10px] text-muted-foreground">+{tags.length - 3}</span>}
    </div>
  )
}

/**
 * Footer: (PRD-268 US-W04) where the ticket stands, what happens next and Try again, then the agent, SLA and how
 * long ago it started (or finished).
 */
function CardFooter({ task, canAct }: { task: BoardTask; canAct: boolean }) {
  const since = task.started_at || task.completed_at
  const timeAgo = since ? formatDistanceToNow(new Date(since), { addSuffix: false }) : null
  const target = canAct ? { ticketId: task.id, missionId: task.mission_id } : NO_RETRY
  return (
    <>
      <RowStatusLabel row={task} target={target} title={task.name} className="mb-1" />
      <div className="flex items-center justify-between mt-1">
        <div className="flex items-center gap-1.5 min-w-0">
          {task.assignee ? (
            <>
              {task.assignee.agent_icon ? (
                <PremiumIcon name={task.assignee.agent_icon} size={14} className="shrink-0" />
              ) : (
                <Bot className="w-3.5 h-3.5 text-primary shrink-0" />
              )}
              <span className="text-[10px] text-muted-foreground truncate">
                {task.assignee.agent_name}
              </span>
            </>
          ) : (
            <span className="text-[10px] text-muted-foreground/50">Unassigned</span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {task.sla_deadline && task.status !== 'done' && (
            <SlaIndicator deadline={task.sla_deadline} />
          )}
          {timeAgo && (
            <span className="text-[10px] text-muted-foreground shrink-0">{timeAgo}</span>
          )}
        </div>
      </div>
    </>
  )
}

/** The card's kind: Mission (and its name), Playbook, Project or Task. */
/** PRD-252 R4: the ticket's number, its type (from what filed it) and its session mark. */
function CardKindBadge({ task }: { task: BoardTask }) {
  const kind = ticketKind(task.source_type)
  const Icon = kind === 'Mission' ? Target : kind === 'Playbook' ? Workflow : kind === 'Routine' ? RefreshCw : ClipboardList
  const tone = kind === 'Mission' ? 'text-primary' : kind === 'Playbook' ? 'text-[hsl(var(--warning))]' : 'text-muted-foreground'
  return (
    <div className="flex items-center gap-1 min-w-0">
      {task.number && <span className="text-[10px] font-semibold text-foreground tabular-nums shrink-0">{task.number}</span>}
      <Icon className={cn('w-3 h-3 shrink-0', tone)} />
      <span className={cn('text-[10px] font-medium uppercase tracking-wider shrink-0', tone)}>{kind}</span>
      {kind === 'Mission' && task.mission_name && (
        <span className="text-[10px] text-primary/60 truncate" title={task.mission_name}>
          · {task.mission_name}
        </span>
      )}
      {runsInSession(task) && (
        <span className="text-[10px] text-[hsl(var(--info))] shrink-0" title="A Claude Code session runs this ticket">· &gt;_ session</span>
      )}
    </div>
  )
}
