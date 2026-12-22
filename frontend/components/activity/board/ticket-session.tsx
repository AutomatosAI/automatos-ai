'use client'

/**
 * PRD-234: the session behind a `runtime: cli` ticket, and the notes a ticket keeps (moved out of
 * board-task-viewer.tsx, PRD-315). The viewer's states show one or the other.
 */
import Link from 'next/link'
import { TerminalSquare } from 'lucide-react'

import { sessionCanvasHref } from '@/lib/chat/runtime-canvas'
import type { BoardTask } from '@/types/board'
import { sessionDenials, denialLine, reviewReason } from './session-denials'
import { sessionNotes, type SessionNote } from './session-notes'
import { SessionPlanPanel } from './session-plan'
import { sessionToolCalls, toolCallVerdict, toolCallTitle, toolDecisionsSummary } from './session-tool-calls'
import { sessionUsageText } from './session-usage'
import { SectionLabel } from './ticket-parts'

// F094: what the session said, what the operator wrote, and the mission's verdict
// when it stopped waiting for this step or was cancelled while it ran.
function SessionNotes({ notes }: { notes: SessionNote[] }) {
  return (
    <ul className="text-xs space-y-1" data-testid="session-notes">
      {notes.map((n, i) => (
        <li key={i}>
          {n.by && (
            <span className="text-muted-foreground">
              {n.by}{n.at ? ` · ${new Date(n.at).toLocaleTimeString()}` : ''}:{' '}
            </span>
          )}
          {n.note}
        </li>
      ))}
    </ul>
  )
}

/** The notes alone, for a ticket no session has claimed yet or one that finished. */
export function NotesSection({ task }: { task: BoardTask }) {
  const notes = sessionNotes(task.runtime_ref)
  if (notes.length === 0) return null
  return (
    <div>
      <SectionLabel icon={<TerminalSquare className="w-3 h-3" />}>Notes</SectionLabel>
      <div className="glass-card rounded-lg p-4 text-sm"><SessionNotes notes={notes} /></div>
    </div>
  )
}

/** Whether a CLI session ran (or runs) the ticket, so it has details to show. */
export function hasSession(task: BoardTask): boolean {
  return task.runtime_ref?.runtime === 'cli'
}

/** The session's name: "Claude Code session". */
export function sessionName(ref: BoardTask['runtime_ref']): string {
  return `${ref?.provider_label || ref?.provider || 'CLI'} session`
}

/** Where the session is: its exit, the tool it is in, or its last event. */
export function sessionState(ref: BoardTask['runtime_ref']): string {
  if (ref?.exit_reason) return `finished (${ref.exit_reason})`
  if (ref?.live_tool) return `running · ${ref.live_tool}`
  return ref?.last_event ? `running · ${ref.last_event}` : 'claimed'
}

export function SessionBlock({ task }: { task: BoardTask }) {
  if (!hasSession(task)) return <NotesSection task={task} />
  return (
    <div>
      <SectionLabel icon={<TerminalSquare className="w-3 h-3" />}>{sessionName(task.runtime_ref)}</SectionLabel>
      <SessionDetails task={task} />
    </div>
  )
}

/** What the session did: its state, its use, what it refused, its plan, its notes, its files and the way back into it. */
export function SessionDetails({ task }: { task: BoardTask }) {
  const ref = task.runtime_ref
  if (!ref) return null
  const notes = sessionNotes(ref)
  const files: string[] = Array.isArray(ref.files_touched) ? ref.files_touched : []
  const usage = ref.usage || {}
  // PRD-239 S7 v2: the session opens in the Runtime Canvas — the host starts or
  // resumes it in the ticket's own folder, no command to copy.
  const sessionId = ref.cli_session_id || ref.session_id
  const interactive = ref.mode === 'terminal'
  return (
    <div className="glass-card rounded-lg p-4 text-sm space-y-2">
      <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs">
        <span className="text-muted-foreground">Provider · model</span>
        <span>{ref.provider || 'claude'}{ref.model ? ` · ${ref.model}` : ''}</span>
        <span className="text-muted-foreground">State</span>
        <span>{sessionState(ref)}</span>
        {sessionUsageText(usage) && (
          <>
            <span className="text-muted-foreground">Tokens</span>
            <span>{sessionUsageText(usage)}</span>
          </>
        )}
        {typeof ref.denials === 'number' && ref.denials > 0 && (
          <>
            <span className="text-muted-foreground">Refused tool calls</span>
            <span>{ref.denials}</span>
          </>
        )}
        {/* F167: every call, by what the host decided — nobody asked, held for the operator, refused */}
        {toolDecisionsSummary(ref) && (
          <>
            <span className="text-muted-foreground">Tool calls</span>
            <span data-testid="session-tool-decisions">{toolDecisionsSummary(ref)}</span>
          </>
        )}
      </div>
      {reviewReason(ref) && (
        <div className="rounded-md border border-[hsl(var(--warning))]/40 bg-[hsl(var(--warning))]/10 p-2 text-xs space-y-1">
          <p>{reviewReason(ref)}</p>
          {sessionDenials(ref).length > 0 && (
            <ul className="font-mono space-y-0.5 max-h-32 overflow-y-auto">
              {sessionDenials(ref).map((d, i) => (
                <li key={i} className="truncate" title={denialLine(d)}>{denialLine(d)}</li>
              ))}
            </ul>
          )}
        </div>
      )}
      <SessionPlanPanel runtimeRef={ref} />
      {notes.length > 0 && (
        <div>
          <p className="text-xs text-muted-foreground mb-1">Notes</p>
          <SessionNotes notes={notes} />
        </div>
      )}
      {files.length > 0 && (
        <div>
          <p className="text-xs text-muted-foreground mb-1">Files touched</p>
          <ul className="text-xs font-mono space-y-0.5 max-h-32 overflow-y-auto">
            {files.map((f) => <li key={f} className="truncate" title={f}>{f}</li>)}
          </ul>
        </div>
      )}
      {sessionToolCalls(ref).length > 0 && (
        <div>
          <p className="text-xs text-muted-foreground mb-1">Recent tool calls</p>
          <ul className="text-xs font-mono space-y-0.5 max-h-32 overflow-y-auto">
            {sessionToolCalls(ref).slice(-10).map((r, i) => (
              <li key={i} className="truncate" title={toolCallTitle(r)}>
                <span className="text-muted-foreground">{r.at ? new Date(r.at).toLocaleTimeString() : ''}</span> {r.tool}{r.subject ? ` · ${r.subject}` : ''}
                {toolCallVerdict(r) && <span className="text-muted-foreground"> — {toolCallVerdict(r)}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
      {sessionId && (
        <div className="flex flex-wrap items-center gap-2" data-testid="session-open">
          <Link
            href={sessionCanvasHref(task.id, ref.explorer_root)}
            className="inline-flex items-center gap-1 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:bg-primary/90"
          >
            <TerminalSquare className="w-3 h-3" /> {interactive && ref.terminal_attached_at ? 'Back to the session' : 'Open the session in the Canvas'}
          </Link>
          <span className="text-xs text-muted-foreground">
            {interactive ? 'An interactive session — you type, on your machine.' : 'Continues this session in a terminal on your machine.'}
          </span>
        </div>
      )}
      {/* PRD-235 W2: the session's folder in chat (Code mode) and in your own editor */}
      {ref.cwd && (
        <div className="flex flex-wrap items-center gap-2 text-xs" data-testid="session-links">
          {ref.cwd && (
            <>
              <a href={`vscode://file${ref.cwd}`} className="rounded-md border border-border/60 px-2 py-1 hover:bg-secondary/40">Open in VS Code</a>
              <a href={`cursor://file${ref.cwd}`} className="rounded-md border border-border/60 px-2 py-1 hover:bg-secondary/40">Open in Cursor</a>
            </>
          )}
        </div>
      )}
    </div>
  )
}
