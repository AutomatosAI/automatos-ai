'use client'

/**
 * PRD-273 US-273-08 — Live import progress, per-category outcomes, document re-indexing
 * counter ("Re-indexing: N of M documents"), unresolved/dropped references, and final Reconnect list.
 */
import { AlertTriangle, CheckCircle2, Loader2, Plug, XCircle } from 'lucide-react'

import type { DroppedReference, UnresolvedItem, WorkspaceImportJob } from '@/lib/workspace-move/api'
import { categoryLabel } from './copy'

interface ImportProgressPanelProps {
  readonly job: WorkspaceImportJob
}

function UnresolvedAndDropped({
  unresolved,
  dropped,
}: {
  readonly unresolved: readonly UnresolvedItem[]
  readonly dropped: readonly DroppedReference[]
}) {
  if (unresolved.length === 0 && dropped.length === 0) return null
  return (
    <div className="mt-3 rounded-md border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs" data-testid="import-progress-unresolved">
      {unresolved.length > 0 && (
        <>
          <p className="m-0 flex items-center gap-1.5 font-medium text-foreground">
            <AlertTriangle className="h-3.5 w-3.5" />
            Not available on this install ({unresolved.length})
          </p>
          <ul className="mt-1 list-disc space-y-0.5 pl-4 text-muted-foreground">
            {unresolved.map((item) => (
              <li key={`${item.kind}:${item.name}`}>
                <span className="font-medium text-foreground">{item.name}</span> ({item.kind})
              </li>
            ))}
          </ul>
        </>
      )}
      {dropped.length > 0 && (
        <p className="mt-1.5 text-muted-foreground" data-testid="import-dropped-refs">
          Dropped {dropped.length} unmapped reference{dropped.length === 1 ? '' : 's'} (missing targets on this install).
        </p>
      )}
    </div>
  )
}

export function ImportProgressPanel({ job }: ImportProgressPanelProps) {
  const active = job.status === 'queued' || job.status === 'running'
  const categories = job.summary.categories ?? {}
  const reindex = job.summary.reindex
  const unresolved = job.summary.unresolved ?? []
  const dropped = job.summary.dropped_references ?? []
  const reconnect = job.summary.reconnect ?? { apps: [], channels: [] }
  const hasReconnect = reconnect.apps.length > 0 || reconnect.channels.length > 0

  return (
    <div
      className="mt-4 rounded-md border border-border bg-muted/20 p-3.5 text-[13px]"
      role="status"
      aria-live="polite"
      data-testid="import-progress"
    >
      <div className="flex items-center gap-2 font-medium text-foreground">
        {active && <Loader2 className="h-4 w-4 animate-spin" />}
        {job.status === 'ready' && !job.error && <CheckCircle2 className="h-4 w-4 text-emerald-500" />}
        {(job.status === 'failed' || Boolean(job.error)) && <XCircle className="h-4 w-4 text-destructive" />}
        <span>
          {active && 'Importing workspace…'}
          {job.status === 'ready' && !job.error && 'Workspace import complete'}
          {job.status === 'ready' && job.error && 'Import finished with category errors'}
          {job.status === 'failed' && (job.error ?? 'Workspace import failed')}
        </span>
      </div>

      {Object.keys(categories).length > 0 && (
        <ul className="mt-2.5 space-y-1 text-xs" data-testid="import-category-outcomes">
          {Object.entries(categories).map(([cat, info]) => (
            <li key={cat} className="flex items-center justify-between gap-2">
              <span className="font-medium text-foreground">{categoryLabel(cat)}</span>
              <span className={info.status === 'failed' ? 'text-destructive' : 'text-muted-foreground'}>
                {info.status === 'failed'
                  ? (info.error ?? 'Failed and rolled back')
                  : `Succeeded (${info.inserted ?? 0} added, ${info.updated ?? 0} updated)`}
              </span>
            </li>
          ))}
        </ul>
      )}

      {reindex && reindex.total > 0 && (
        <div className="mt-3 rounded bg-background/60 px-2.5 py-2 text-xs" data-testid="import-reindex-progress">
          <span className="font-medium text-foreground">
            Re-indexing: {reindex.completed} of {reindex.total} documents
          </span>
          {reindex.failed > 0 && <span className="ml-2 text-destructive">({reindex.failed} failed)</span>}
        </div>
      )}

      <UnresolvedAndDropped unresolved={unresolved} dropped={dropped} />

      {hasReconnect && (
        <div className="mt-3 rounded-md border border-border bg-background/60 p-2.5 text-xs" data-testid="import-reconnect-list">
          <p className="m-0 flex items-center gap-1.5 font-medium text-foreground">
            <Plug className="h-3.5 w-3.5" />
            Reconnect on this install
          </p>
          <p className="mt-1 text-muted-foreground">
            Credentials never travel in workspace files. Reconnect these in Settings → Channels and Credentials:
          </p>
          {reconnect.apps.length > 0 && (
            <p className="mt-1 text-foreground" data-testid="reconnect-apps">
              Apps: {reconnect.apps.join(', ')}
            </p>
          )}
          {reconnect.channels.length > 0 && (
            <p className="mt-0.5 text-foreground" data-testid="reconnect-channels">
              Channels: {reconnect.channels.join(', ')}
            </p>
          )}
        </div>
      )}
    </div>
  )
}
