'use client'

import { useState } from 'react'

import { ErrorNote, type ErrorNoteText, LoadFailedNote } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { errorText } from '@/lib/error-text'
import {
  approvePdlcCompoundSupersede,
  getPdlcCompoundDrill,
  proposePdlcCompoundPr,
  rejectPdlcCompoundLearning,
  type PdlcAcademyDrill,
  type PdlcCompoundDecision,
  type PdlcCompoundLearning,
} from '@/lib/api/pdlc-compound'
import { CompoundQueueCard } from './pdlc-compound-queue-parts'

const DECISION_FILTERS: readonly ('ALL' | PdlcCompoundDecision)[] = [
  'ALL', 'ACCEPT', 'SUPERSEDE_REQUIRED', 'HOLD_FOR_HUMAN', 'REJECT',
]

export interface PdlcCompoundQueuePanelProps {
  items: readonly PdlcCompoundLearning[]
  initialDecisionFilter?: 'ALL' | PdlcCompoundDecision
  decisionFilter?: 'ALL' | PdlcCompoundDecision
  onDecisionFilterChange?: (filter: 'ALL' | PdlcCompoundDecision) => void
  total?: number
  loadingMore?: boolean
  onLoadMore?: () => void
  busyIds?: ReadonlySet<string>
  patchDiffs?: Readonly<Record<string, string>>
  error?: ErrorNoteText | null
  /** Why the list could not load; `onRetry` loads it again. The filters stay, so another one can be tried. */
  loadError?: ErrorNoteText | null
  onRetry?: () => void
  loading?: boolean
  onApproveSupersede?: (learningId: string, reason: string) => void | Promise<unknown>
  onProposePr?: (learningId: string) => void | Promise<unknown>
  onReject?: (learningId: string, reason: string) => void | Promise<unknown>
  onLoadDrill?: (learningId: string) => Promise<PdlcAcademyDrill>
}

function togglePendingId(prev: ReadonlySet<string>, id: string, active: boolean): Set<string> {
  const next = new Set(prev)
  if (active) next.add(id)
  else next.delete(id)
  return next
}

/** PRD-325 Wave 3: Human-governed Compound Learning queue with supersede gating and diff/drill previews. */
export function PdlcCompoundQueuePanel({
  items, initialDecisionFilter = 'ALL', decisionFilter: controlledFilter, onDecisionFilterChange,
  total, loading = false, loadingMore = false, onLoadMore, busyIds, patchDiffs, error = null, loadError = null, onRetry,
  onApproveSupersede, onProposePr, onReject, onLoadDrill,
}: PdlcCompoundQueuePanelProps) {
  const [localFilter, setLocalFilter] = useState<'ALL' | PdlcCompoundDecision>(initialDecisionFilter)
  const [localError, setLocalError] = useState<ErrorNoteText | null>(null)
  const [pendingIds, setPendingIds] = useState<ReadonlySet<string>>(() => new Set())
  const [localDiffs, setLocalDiffs] = useState<Record<string, string>>({})

  const activeFilter = controlledFilter ?? localFilter
  const filtered = controlledFilter !== undefined || activeFilter === 'ALL'
    ? items
    : items.filter((item) => item.decision === activeFilter)

  const handleFilterClick = (next: 'ALL' | PdlcCompoundDecision) => {
    if (onDecisionFilterChange) onDecisionFilterChange(next)
    else setLocalFilter(next)
  }

  const runAction = async (id: string, fn: () => Promise<unknown>, fallbackError: string) => {
    setLocalError(null)
    setPendingIds((prev) => togglePendingId(prev, id, true))
    try {
      const res = await fn()
      if (res && typeof res === 'object' && 'patch_diff' in res && typeof res.patch_diff === 'string') {
        const diff = res.patch_diff
        setLocalDiffs((prev) => ({ ...prev, [id]: diff }))
      }
    } catch (err) {
      setLocalError(errorText(err, fallbackError))
    } finally {
      setPendingIds((prev) => togglePendingId(prev, id, false))
    }
  }

  const handleApproveSupersede = (id: string, reason: string) =>
    runAction(id, () => Promise.resolve(onApproveSupersede ? onApproveSupersede(id, reason) : approvePdlcCompoundSupersede(id, reason)), 'Could not approve supersede for this learning.')
  const handleProposePr = (id: string) =>
    runAction(id, () => Promise.resolve(onProposePr ? onProposePr(id) : proposePdlcCompoundPr(id)), 'Could not propose pull request for this learning.')
  const handleReject = (id: string, reason: string) =>
    runAction(id, () => Promise.resolve(onReject ? onReject(id, reason) : rejectPdlcCompoundLearning(id, reason)), 'Could not reject this learning.')
  const handleLoadDrill = (id: string): Promise<PdlcAcademyDrill> =>
    onLoadDrill ? onLoadDrill(id) : getPdlcCompoundDrill(id)

  const activeError = error || localError
  const hasMore = items.length > 0 && typeof total === 'number' && items.length < total && Boolean(onLoadMore)
  const displayCount = typeof total === 'number' ? total : filtered.length

  return (
    <section aria-label="Compound Learning Queue" data-testid="pdlc-compound-queue-panel" className="rounded-xl border border-border bg-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-0.5">
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold text-foreground">Compound Learning Queue</h2>
            {!(filtered.length === 0 && (loading || loadError)) && (
              <span className="rounded-full border border-border bg-muted/50 px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
                {displayCount}
              </span>
            )}
          </div>
          <p className="text-xs text-muted-foreground">Review Stage B1/B2 decisions, resolve rule conflicts, and propose rule PRs.</p>
        </div>
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter by decision">
          {DECISION_FILTERS.map((filter) => (
            <Button
              key={filter}
              type="button"
              size="sm"
              aria-pressed={activeFilter === filter}
              variant={activeFilter === filter ? 'default' : 'outline'}
              onClick={() => handleFilterClick(filter)}
            >
              {filter === 'ALL' ? 'All' : filter}
            </Button>
          ))}
        </div>
      </div>

      <ErrorNote error={activeError} className="rounded-lg border border-destructive/40 bg-destructive/10 p-2.5" />

      {onRetry && <LoadFailedNote error={loadError} loading={loading || loadingMore} onRetry={onRetry} />}

      {loading ? (
        <p role="status" className="text-sm text-muted-foreground">Loading…</p>
      ) : loadError && filtered.length === 0 ? null : filtered.length === 0 ? (
        <p data-testid="pdlc-compound-queue-empty" className="text-sm text-muted-foreground">No compound learnings match the current view.</p>
      ) : (
        <div className="space-y-3">
          {filtered.map((item) => (
            <CompoundQueueCard
              key={item.id}
              item={item}
              busy={(busyIds?.has(item.id) ?? false) || pendingIds.has(item.id)}
              patchDiff={patchDiffs?.[item.id] ?? localDiffs[item.id]}
              onApproveSupersede={handleApproveSupersede}
              onProposePr={handleProposePr}
              onReject={handleReject}
              onLoadDrill={handleLoadDrill}
            />
          ))}
        </div>
      )}

      {hasMore && (
        <div className="flex justify-center pt-1">
          <Button type="button" variant="outline" size="sm" data-testid="compound-load-more" disabled={loadingMore} onClick={() => onLoadMore?.()}>
            {loadingMore ? 'Loading...' : `Load more (${items.length} / ${total})`}
          </Button>
        </div>
      )}
    </section>
  )
}
