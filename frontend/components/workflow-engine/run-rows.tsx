import Link from 'next/link'
import { AlertTriangle } from 'lucide-react'

import { StatusBadge } from '@/components/shared'
import { formatRelative } from '@/lib/format-relative'
import { workflowRunHref } from '@/lib/workflow-links'
import type { WorkflowRunRow } from '@/types/workflows'
import { ENGINE, NOBODY_CAN, RUN_STATES } from './say'

/** Runs as rows: what each one waits for, on whom and since when. */
export function RunRows({ runs, label }: { runs: WorkflowRunRow[]; label: string }) {
  return (
    <ul aria-label={label} className="divide-y divide-border rounded-xl border border-border bg-card">
      {runs.map((run) => (
        <li key={run.id}>
          <Link
            href={workflowRunHref(run.id) as any}
            className="flex flex-col gap-1 px-4 py-3 transition-colors hover:bg-secondary/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
          >
            <span className="flex flex-wrap items-center gap-2">
              <span className="min-w-0 break-words text-sm font-medium text-foreground">{run.title}: {run.about}</span>
              <StatusBadge status={RUN_STATES[run.state].status} size="sm">{RUN_STATES[run.state].says}</StatusBadge>
            </span>
            {run.waits.map((wait) => (
              <span key={wait.step} className="text-xs text-muted-foreground">
                {wait.title}: {wait.why}, since {formatRelative(wait.since)}
              </span>
            ))}
            {run.waits.some((wait) => wait.stuck && wait.step !== ENGINE) && (
              <span className="flex items-center gap-1 text-xs font-medium text-foreground">
                <AlertTriangle className="h-3.5 w-3.5 text-warning" aria-hidden="true" /> {NOBODY_CAN}
              </span>
            )}
            {run.ended_at && <span className="text-xs text-muted-foreground">{run.outcome}, {formatRelative(run.ended_at)}</span>}
          </Link>
        </li>
      ))}
    </ul>
  )
}
