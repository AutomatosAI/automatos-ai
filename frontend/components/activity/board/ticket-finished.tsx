'use client'

/**
 * A ticket whose run ended, done or failed (moved out of board-task-viewer.tsx, PRD-315).
 *
 * PRD-315 2.23: a failed ticket opened to its error and Run Now alone. It now reads as a done one does: what it was
 * asked to do, its error, the result or the draft it kept, its notes and its times. Run Now, under it, starts it
 * again, so Re-run is a done ticket's only.
 */
import { formatDistanceToNow } from 'date-fns'
import { AlertCircle, CheckCircle2, FileText, RotateCcw } from 'lucide-react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { hasResult } from '@/hooks/card-result'
import { cn } from '@/lib/utils'
import type { BoardTask } from '@/types/board'
import { AwaitedResult } from './awaited-result'
import { SectionLabel, TicketTimes } from './ticket-parts'
import { NotesSection } from './ticket-session'

/** F243: a redo that failed keeps the draft it was correcting on the card's face (#0171, #0174). */
export function KeptDraft({ task }: { task: BoardTask }) {
  if (!task.kept_draft || hasResult(task)) return null
  return (
    <div>
      <SectionLabel icon={<FileText className="w-3 h-3" />}>Your last draft (this run failed; the draft is kept)</SectionLabel>
      <div className="glass-card rounded-lg p-5 text-sm whitespace-pre-wrap max-h-[500px] overflow-y-auto leading-relaxed">
        {task.kept_draft}
      </div>
    </div>
  )
}

function OutcomeBanner({ failed, completedAt }: { failed: boolean; completedAt?: string }) {
  const Icon = failed ? AlertCircle : CheckCircle2
  const tone = failed ? 'text-destructive' : 'text-[hsl(var(--success))]'
  return (
    <div
      className={cn(
        'flex items-center gap-3 px-4 py-3 rounded-lg border',
        failed ? 'bg-destructive/10 border-destructive/20' : 'bg-[hsl(var(--success))]/10 border-[hsl(var(--success))]/20',
      )}
      data-testid="outcome-banner"
    >
      <Icon className={cn('w-5 h-5 shrink-0', tone)} />
      <div className="flex-1">
        <p className={cn('text-sm font-medium', tone)}>{failed ? 'Ticket Failed' : 'Ticket Completed'}</p>
        {completedAt && (
          <p className="text-xs text-muted-foreground mt-0.5">
            {formatDistanceToNow(new Date(completedAt), { addSuffix: true })}
          </p>
        )}
      </div>
    </div>
  )
}

function WhatItWasAsked({ description }: { description: string }) {
  return (
    <div>
      <SectionLabel>Ticket Description</SectionLabel>
      <div className="glass-card rounded-lg p-4 text-sm text-muted-foreground whitespace-pre-wrap leading-relaxed">
        {description}
      </div>
    </div>
  )
}

export function FinishedContent({ task, onStatusChange }: { task: BoardTask; onStatusChange: (status: string) => void }) {
  const canAct = useCanAct()  // PRD-292 §4.10: no Re-run for a viewer
  const inFailed = task.status === 'failed'
  // A done ticket's result says what the work was; a failed one is read by what it was asked to do.
  const asked = task.description && (inFailed || !hasResult(task)) ? task.description : null

  return (
    <div className="space-y-6">
      <OutcomeBanner failed={inFailed || task.error_message != null} completedAt={task.completed_at} />

      {inFailed && asked && <WhatItWasAsked description={asked} />}

      {task.error_message && (
        <div>
          <SectionLabel>Error Details</SectionLabel>
          <div className="rounded-lg bg-destructive/10 border border-destructive/20 p-4">
            <p className="text-sm text-destructive font-mono whitespace-pre-wrap">{task.error_message}</p>
          </div>
        </div>
      )}

      {task.result && (
        <div>
          <SectionLabel icon={<FileText className="w-3 h-3" />}>Result</SectionLabel>
          <div className="glass-card rounded-lg p-5 text-sm whitespace-pre-wrap max-h-[500px] overflow-y-auto leading-relaxed">
            {String(task.result)}
          </div>
        </div>
      )}

      <AwaitedResult task={task} />

      <KeptDraft task={task} />

      {/* F094: the notes, the mission's verdict among them, stay on a finished ticket */}
      <NotesSection task={task} />

      {!inFailed && asked && <WhatItWasAsked description={asked} />}

      <TicketTimes task={task} />

      {canAct && !inFailed && task.type !== 'playbook' && (
        <div className="flex gap-3 pt-2 border-t border-border/30">
          <Button variant="outline" onClick={() => onStatusChange('in_progress')}>
            <RotateCcw className="w-4 h-4 mr-2" />
            Re-run Ticket
          </Button>
        </div>
      )}
    </div>
  )
}
