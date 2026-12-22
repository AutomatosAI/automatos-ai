'use client'

import { Bot, Clock, Loader2, FileText, ExternalLink, Tag, Workflow, Play, TerminalSquare } from 'lucide-react'
import { TaskDeliverablesPanel } from './task-deliverables-panel'
import { ReviewVerdict } from './review-verdict'
import { MissionVerdict } from './mission-verdict'
import { TicketQuestions } from './ticket-questions'
import { TicketApprovals } from './ticket-approvals'
import { TicketChanges } from '@/components/changes/ticket-changes'
import { TicketPullRequestSection } from './ticket-pull-request'
import { useLiveTask } from './use-live-task'
import { CancelledBanner, TicketActionsBar } from './ticket-actions-bar'
import { stageReason } from './ticket-stage'
import { FinishedContent } from './ticket-finished'
import { runsInSession, ticketKind } from './ticket-kind'
import { MetadataGrid, SectionLabel, TicketTimes, runSoFar } from './ticket-parts'
import { NotesSection, SessionBlock } from './ticket-session'
import { viewerTitle } from './ticket-title'
import { isMissionTicket } from './ticket-actions'
import Link from 'next/link'
import { toast } from 'sonner'
import { blockedLine } from './blocked-reason'
import { useGrantApproval } from '@/hooks/use-approval-grants'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { PremiumIcon } from '@/components/shared'
import { formatDistanceToNow } from 'date-fns'
import type { BoardTask } from '@/types/board'
import { PRIORITY_CONFIG, STATUS_CONFIG } from '@/types/board'
import { useUpdateTaskStatus, useRunTask } from '@/hooks/use-board-tasks'
import { useRouter } from 'next/navigation'
import { cn } from '@/lib/utils'
import { sectionHref } from '@/lib/command-center/sections'
import { playbookRunHref } from '@/lib/ticket-links'
import { useCanAct } from '@/components/command-center/use-can-act'

interface BoardTaskViewerProps {
  task: BoardTask | null
  open: boolean
  onOpenChange: (open: boolean) => void
  /** PRD-252 R1: opened from a question link — that question is highlighted. */
  focusQuestionId?: number | null
}

// ── Status-specific content panels ───────────────────────────────────

function BlockedContent({ task, onStatusChange }: { task: BoardTask; onStatusChange: (status: string) => void }) {
  const grantApproval = useGrantApproval()
  const canAct = useCanAct()  // PRD-292 §4.10: a viewer reads the panel; Approve and Move are not drawn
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
        <div className="flex flex-wrap items-center gap-2">
          {canAct && grantId && (
            <Button
              size="sm"
              disabled={grantApproval.isLoading}
              onClick={() => grantApproval.mutate(grantId, {
                onSuccess: () => toast.success(`Approved — the ticket goes back to the queue and starts on the next claim`),
                onError: (err) => toast.error(err instanceof Error ? err.message : 'Could not grant the approval'),
              })}
            >
              {grantApproval.isLoading ? 'Approving…' : 'Approve'}
            </Button>
          )}
          {canAct && (
            <Button size="sm" variant="outline" onClick={() => onStatusChange('in_progress')}>
              Move to In Progress
            </Button>
          )}
          <Link href={sectionHref('governance') as any} className="text-xs text-muted-foreground hover:text-foreground">
            Open Command Center → Governance
          </Link>
        </div>
        {canAct && (
          <p className="text-xs text-muted-foreground">
            Moving the ticket to In Progress or pressing Run Now counts as your approval too; the policy only holds tickets nobody clicked.
          </p>
        )}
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

function AssignedContent({ task }: { task: BoardTask }) {
  return (
    <div className="space-y-6">
      {/* PRD-234: a Claude Code agent's ticket waits for the paired host; when
          none is online the backend writes why on the ticket — show it instead
          of a silent 'assigned'. */}
      {task.blocked_reason && (
        <div className="flex items-start gap-3 px-4 py-3 rounded-lg bg-[hsl(var(--warning))]/10 border border-[hsl(var(--warning))]/30" data-testid="assigned-waiting-host">
          <TerminalSquare className="w-4 h-4 mt-0.5 text-[hsl(var(--warning))] shrink-0" />
          <div className="text-sm">
            <p className="font-medium text-[hsl(var(--warning))]">Waiting for your CLI host</p>
            <p className="text-xs text-muted-foreground mt-0.5">{task.blocked_reason}</p>
          </div>
        </div>
      )}
      <MetadataGrid task={task} />
      <NotesSection task={task} />

      {task.description && (
        <div>
          <SectionLabel>Description</SectionLabel>
          <div className="glass-card rounded-lg p-4 text-sm whitespace-pre-wrap leading-relaxed">
            {task.description}
          </div>
        </div>
      )}

      {task.tags.length > 0 && (
        <div>
          <SectionLabel icon={<Tag className="w-3 h-3" />}>Tags</SectionLabel>
          <div className="flex flex-wrap gap-1.5">
            {task.tags.map((tag) => (
              <span key={tag} className="text-xs px-2.5 py-1 rounded-full bg-secondary/50 text-muted-foreground border border-border/30">
                {tag}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function InProgressContent({ task }: { task: BoardTask }) {
  return (
    <div className="space-y-6">
      {/* Live status banner */}
      <div className="flex items-center gap-3 px-4 py-3 rounded-lg bg-[hsl(var(--info))]/10 border border-[hsl(var(--info))]/20">
        <Loader2 className="w-5 h-5 text-[hsl(var(--info))] animate-spin shrink-0" />
        <div className="flex-1">
          <p className="text-sm font-medium text-[hsl(var(--info))]">Agent is working on this task...</p>
          {task.started_at && (
            <p className="text-xs text-muted-foreground mt-0.5" data-testid="run-so-far">{runSoFar(task.started_at)}</p>
          )}
        </div>
      </div>

      {/* Step progress */}
      {task.step_progress && (
        <div>
          <div className="flex items-center justify-between mb-2">
            <SectionLabel>Progress</SectionLabel>
            <span className="text-xs text-muted-foreground font-mono">
              {task.step_progress.current}/{task.step_progress.total}
            </span>
          </div>
          <div className="h-2.5 bg-secondary/50 rounded-full overflow-hidden">
            <div
              className="h-full bg-[hsl(var(--info))] rounded-full transition-all duration-300"
              style={{ width: `${(task.step_progress.current / task.step_progress.total) * 100}%` }}
            />
          </div>
        </div>
      )}

      <MetadataGrid task={task} />

      {task.description && (
        <div>
          <SectionLabel>Task Description</SectionLabel>
          <div className="glass-card rounded-lg p-4 text-sm whitespace-pre-wrap text-muted-foreground leading-relaxed">
            {task.description}
          </div>
        </div>
      )}

      {/* Live output */}
      <SessionBlock task={task} />
      <TaskDeliverablesPanel taskId={task.id} />

      {task.result && (
        <div>
          <SectionLabel>Live Output</SectionLabel>
          <div className="glass-card rounded-lg p-4 text-xs font-mono whitespace-pre-wrap max-h-[400px] overflow-y-auto border border-[hsl(var(--info))]/10">
            {String(task.result)}
          </div>
        </div>
      )}
    </div>
  )
}

function ReviewContent({ task, onDecided }: { task: BoardTask; onDecided: () => void }) {
  const reason = stageReason(task)  // PRD-252 R3: why it is in review
  // D6: a mission's card and its steps are decided on the mission, never by ticket verdict;
  // F242: except a step the owner asked to check, which waits for their Approve or Reject
  const missionDecides = isMissionTicket(task) && task.review_reason !== 'asked'
  const canAct = useCanAct()  // PRD-292 §4.10: a viewer reads the result; the verdict buttons are not drawn
  return (
    <div className="space-y-6">
      {/* Review banner */}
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

      <SessionBlock task={task} />
      <TaskDeliverablesPanel taskId={task.id} />

      {/* Agent result — the main attraction */}
      {task.result ? (
        <div>
          <SectionLabel icon={<FileText className="w-3 h-3" />}>Agent Result</SectionLabel>
          <div className="glass-card rounded-lg p-5 text-sm whitespace-pre-wrap max-h-[500px] overflow-y-auto leading-relaxed">
            {String(task.result)}
          </div>
        </div>
      ) : (
        <div className="glass-card rounded-lg p-5 text-center text-muted-foreground">
          <FileText className="w-8 h-8 mx-auto mb-2 opacity-50" />
          <p className="text-sm">No result data available yet.</p>
          <p className="text-xs mt-1">The agent may still be processing or the result was empty.</p>
        </div>
      )}

      {/* Original task for reference */}
      {task.description && (
        <div>
          <SectionLabel>Original Task</SectionLabel>
          <div className="glass-card rounded-lg p-4 text-sm text-muted-foreground whitespace-pre-wrap leading-relaxed">
            {task.description}
          </div>
        </div>
      )}

      <TicketTimes task={task} />

      {/* PRD-252 R2: Reject with the owner's words, or Approve, named for what it does.
          D6: a mission's plan is decided with the mission's own buttons; a step is its mission's to check. */}
      {canAct && (missionDecides ? <MissionVerdict task={task} onDecided={onDecided} /> : <ReviewVerdict task={task} onDecided={onDecided} />)}
    </div>
  )
}

// PRD-252 R7: a cancelled or closed ticket opened to an empty viewer.
function CancelledContent({ task }: { task: BoardTask }) {
  return (
    <div className="space-y-6">
      <CancelledBanner task={task} />
      {task.description && (
        <div>
          <SectionLabel>Task Description</SectionLabel>
          <div className="glass-card rounded-lg p-4 text-sm text-muted-foreground whitespace-pre-wrap leading-relaxed">
            {task.description}
          </div>
        </div>
      )}
      {task.result && (
        <div>
          <SectionLabel icon={<FileText className="w-3 h-3" />}>Last result</SectionLabel>
          <div className="glass-card rounded-lg p-5 text-sm whitespace-pre-wrap max-h-[400px] overflow-y-auto leading-relaxed">
            {String(task.result)}
          </div>
        </div>
      )}
      <NotesSection task={task} />
    </div>
  )
}

// ── Helpers ──────────────────────────────────────────────────────────

/** A Playbook ticket's run, on its own page. */
function PlaybookRunLink({ task, onClose }: { task: BoardTask; onClose: () => void }) {
  const router = useRouter()
  if (task.type !== 'playbook' || !task.planning_data?.execution_id) return null

  const execId = task.planning_data.execution_id
  const playbookId = task.planning_data.playbook_id

  return (
    <Button
      variant="outline"
      className="w-full"
      onClick={() => {
        onClose()
        router.push(playbookRunHref(String(execId), playbookId ?? '') as any)
      }}
    >
      <ExternalLink className="w-4 h-4 mr-2" />
      Open the run
    </Button>
  )
}

/** PRD-161 S5: Run Now — dispatch a failed, idle or blocked task through the board loop. Not drawn for a viewer (PRD-292 §4.10). */
function RunNow({ task }: { task: BoardTask }) {
  const runTask = useRunTask()
  const canAct = useCanAct()
  const runnable = ['assigned', 'inbox', 'failed', 'blocked'].includes(task.status)
  if (!canAct || !runnable) return null
  return (
    <div className="mt-4">
      <Button onClick={() => runTask.mutate({ taskId: task.id })} disabled={runTask.isLoading || !task.assignee} className="w-full">
        <Play className="w-4 h-4 mr-2" />
        {runTask.isLoading ? 'Dispatching…' : 'Run Now'}
      </Button>
      {!task.assignee && (
        <p className="text-xs text-muted-foreground mt-1.5 text-center">
          Assign an agent to run this task.
        </p>
      )}
    </div>
  )
}

// ── Main Modal ──────────────────────────────────────────────────────

export function BoardTaskViewer({ task: propTask, open, onOpenChange, focusQuestionId }: BoardTaskViewerProps) {
  const task = useLiveTask(propTask)
  const updateStatus = useUpdateTaskStatus()

  if (!task) return null

  const statusConf = STATUS_CONFIG[task.status] ?? STATUS_CONFIG['inbox']
  const priorityConf = PRIORITY_CONFIG[task.priority]

  const handleStatusChange = (newStatus: string) => {
    updateStatus.mutate({ taskId: task.id, status: newStatus as any })
    if (newStatus === 'done') {
      onOpenChange(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-[760px] md:max-w-[860px] max-h-[85vh] overflow-hidden flex flex-col p-0">
        {/* Header */}
        <div className="px-6 pt-5 pb-4 border-b border-border/30">
          <div className="flex items-start justify-between gap-4 pr-8">
            <div className="space-y-2 min-w-0 flex-1">
              <DialogTitle className="text-lg font-semibold leading-tight">
                {/* PRD-252 R4: number, type and title, so two same-titled tickets differ */}
                {task.number && <span className="mr-2 font-mono text-sm text-muted-foreground tabular-nums">{task.number}</span>}
                {viewerTitle(task)}
              </DialogTitle>
              <DialogDescription className="flex items-center gap-2 flex-wrap">
                {/* Status badge */}
                <span className={cn(
                  'inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-0.5 rounded-full border',
                  task.status === 'in_progress' && 'bg-[hsl(var(--info))]/10 border-[hsl(var(--info))]/30 text-[hsl(var(--info))]',
                  task.status === 'review' && 'bg-[hsl(var(--warning))]/10 border-[hsl(var(--warning))]/30 text-[hsl(var(--warning))]',
                  task.status === 'done' && 'bg-[hsl(var(--success))]/10 border-[hsl(var(--success))]/30 text-[hsl(var(--success))]',
                  (task.status === 'inbox' || task.status === 'assigned') && 'bg-secondary/50 border-border/30 text-muted-foreground',
                )}>
                  {task.status === 'in_progress' && <Loader2 className="w-3 h-3 animate-spin" />}
                  <div className={cn('w-1.5 h-1.5 rounded-full', statusConf.dotColor)} />
                  {stageReason(task)?.stage ?? statusConf.label}
                </span>

                {/* Priority badge */}
                <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
                  <div className="w-2 h-2 rounded-full" style={{ backgroundColor: priorityConf.color }} />
                  <span className="capitalize">{task.priority}</span>
                </span>

                {/* PRD-252 R4: the type, from what filed it, and a session mark */}
                <span className="inline-flex items-center gap-1 text-xs font-medium px-2 py-0.5 rounded-full bg-primary/10 border border-primary/20 text-primary">
                  <Workflow className="w-3 h-3" />
                  {ticketKind(task.source_type)}
                  {runsInSession(task) && <span className="text-[hsl(var(--info))]">· &gt;_ session</span>}
                </span>

                {/* Agent */}
                {task.assignee && (
                  <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
                    {task.assignee.agent_icon ? (
                      <PremiumIcon name={task.assignee.agent_icon} size={14} />
                    ) : (
                      <Bot className="w-3.5 h-3.5 text-primary" />
                    )}
                    {task.assignee.agent_name}
                  </span>
                )}
              </DialogDescription>
              {/* PRD-252 R7: assign and cancel without leaving the board */}
              <TicketActionsBar task={task} />
            </div>
          </div>
        </div>

        {/* Scrollable content area */}
        <div className="flex-1 overflow-y-auto px-6 py-5">
          <TicketQuestions taskId={task.id} focusQuestionId={focusQuestionId} />
          <TicketApprovals taskId={task.id} blockedReason={task.status === 'blocked' ? task.blocked_reason : null} focusGrantId={focusQuestionId} />
          <TicketChanges taskId={task.id} focusGrantId={focusQuestionId} />
          <TicketPullRequestSection pullRequest={task.pull_request} taskId={task.id} />
          {(task.status === 'inbox' || task.status === 'assigned') && <AssignedContent task={task} />}
          {task.status === 'blocked' && <BlockedContent task={task} onStatusChange={handleStatusChange} />}
          {task.status === 'in_progress' && <InProgressContent task={task} />}
          {task.status === 'review' && <ReviewContent task={task} onDecided={() => onOpenChange(false)} />}
          {/* PRD-315 2.23: a failed ticket reads as a done one does; Run Now, below, starts it again */}
          {(task.status === 'done' || task.status === 'failed') && <FinishedContent task={task} onStatusChange={handleStatusChange} />}
          {(task.status === 'cancelled' || task.status === 'closed') && <CancelledContent task={task} />}

          <RunNow task={task} />

          <div className="mt-4">
            <PlaybookRunLink task={task} onClose={() => onOpenChange(false)} />
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}
