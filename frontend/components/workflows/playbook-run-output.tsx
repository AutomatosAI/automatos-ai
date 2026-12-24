'use client'

import type { ReactNode } from 'react'
import { AlertCircle, CheckCircle, Loader2 } from 'lucide-react'

import type { PlaybookRun } from './use-playbook-run'

/** What the page says while the run cannot be read. It goes when a read succeeds. */
const UNREADABLE = 'This run cannot be read right now. The page keeps trying.'

interface PlaybookRunOutputProps {
  readonly run: PlaybookRun | undefined
  readonly unreadable: boolean
}

function FinalOutput({ output, durationMs }: { readonly output: string; readonly durationMs?: number }) {
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2 mb-2">
        <CheckCircle className="w-4 h-4 text-success" />
        <h3 className="text-sm font-semibold text-success">Execution Complete</h3>
        {durationMs ? <span className="text-xs text-muted-foreground ml-auto">{(durationMs / 1000).toFixed(1)}s total</span> : null}
      </div>
      <pre className="text-sm text-foreground/90 whitespace-pre-wrap break-words">{output}</pre>
    </div>
  )
}

function Stopped({ run }: { readonly run: PlaybookRun }) {
  const cancelled = run.status === 'cancelled'
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2 mb-2">
        <AlertCircle className="w-4 h-4 text-destructive" />
        <h3 className="text-sm font-semibold text-destructive">{cancelled ? 'Execution Cancelled' : 'Execution Failed'}</h3>
      </div>
      <p className="text-sm text-destructive/80">{run.error_message || (cancelled ? 'Cancelled by user' : 'Unknown error')}</p>
    </div>
  )
}

function StepsRunning({ run }: { readonly run: PlaybookRun | undefined }) {
  return (
    <div className="flex flex-col items-center justify-center h-full text-center">
      <Loader2 className="w-8 h-8 animate-spin text-[hsl(var(--info))] mb-3" />
      <p className="text-sm text-muted-foreground">Running the steps...</p>
      <p className="text-xs text-muted-foreground/60 mt-1">
        Step {run?.current_step || 0} of {run?.total_steps || '?'}
      </p>
    </div>
  )
}

function bodyOf(run: PlaybookRun | undefined): ReactNode {
  const output = run?.output_data
  if (run?.status === 'completed' && output?.final_output) {
    return <FinalOutput output={output.final_output} durationMs={output.total_duration_ms} />
  }
  if (run?.status === 'failed' || run?.status === 'cancelled') return <Stopped run={run} />
  return <StepsRunning run={run} />
}

/** What a run produced, why it stopped, or how far it is. */
export function PlaybookRunOutput({ run, unreadable }: PlaybookRunOutputProps) {
  return (
    <div className="flex-1 glass-panel rounded-2xl p-4 overflow-auto theater-scrollbar">
      {unreadable && (
        <p role="status" className="mb-3 flex items-center gap-2 text-sm text-muted-foreground">
          <AlertCircle className="w-4 h-4 shrink-0 text-[hsl(var(--warning))]" aria-hidden="true" />
          {UNREADABLE}
        </p>
      )}
      {/* Before the first answer nothing says the steps are running, so a page that cannot read the run claims nothing. */}
      {(run || !unreadable) && bodyOf(run)}
    </div>
  )
}
