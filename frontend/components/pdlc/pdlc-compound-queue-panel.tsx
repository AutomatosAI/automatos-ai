'use client'

import { useState } from 'react'

import { Button } from '@/components/ui/button'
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
  'ALL',
  'ACCEPT',
  'SUPERSEDE_REQUIRED',
  'HOLD_FOR_HUMAN',
  'REJECT',
]

export interface PdlcCompoundQueuePanelProps {
  items: readonly PdlcCompoundLearning[]
  initialDecisionFilter?: 'ALL' | PdlcCompoundDecision
  busyId?: string | null
  error?: string | null
  onApproveSupersede?: (learningId: string, reason: string) => void | Promise<unknown>
  onProposePr?: (learningId: string) => void | Promise<unknown>
  onReject?: (learningId: string, reason: string) => void | Promise<unknown>
  onLoadDrill?: (learningId: string) => Promise<PdlcAcademyDrill>
}

/** PRD-325 Wave 3: Human-governed Compound Learning queue with supersede gating and drill previews. */
export function PdlcCompoundQueuePanel({
  items,
  initialDecisionFilter = 'ALL',
  busyId = null,
  error = null,
  onApproveSupersede,
  onProposePr,
  onReject,
  onLoadDrill,
}: PdlcCompoundQueuePanelProps) {
  const [decisionFilter, setDecisionFilter] = useState<'ALL' | PdlcCompoundDecision>(
    initialDecisionFilter,
  )
  const [localError, setLocalError] = useState<string | null>(null)
  const [pendingId, setPendingId] = useState<string | null>(null)

  const filtered =
    decisionFilter === 'ALL' ? items : items.filter((item) => item.decision === decisionFilter)

  const runAction = async (id: string, fn: () => Promise<unknown>, fallbackError: string) => {
    setLocalError(null)
    setPendingId(id)
    try {
      await fn()
    } catch {
      setLocalError(fallbackError)
    } finally {
      setPendingId(null)
    }
  }

  const handleApproveSupersede = (id: string, reason: string) =>
    runAction(
      id,
      () => Promise.resolve(onApproveSupersede ? onApproveSupersede(id, reason) : approvePdlcCompoundSupersede(id, reason)),
      'Could not approve supersede for this learning.',
    )

  const handleProposePr = (id: string) =>
    runAction(
      id,
      () => Promise.resolve(onProposePr ? onProposePr(id) : proposePdlcCompoundPr(id)),
      'Could not propose pull request for this learning.',
    )

  const handleReject = (id: string, reason: string) =>
    runAction(
      id,
      () => Promise.resolve(onReject ? onReject(id, reason) : rejectPdlcCompoundLearning(id, reason)),
      'Could not reject this learning.',
    )

  const handleLoadDrill = (id: string): Promise<PdlcAcademyDrill> =>
    onLoadDrill ? onLoadDrill(id) : getPdlcCompoundDrill(id)

  const activeError = error || localError
  const effectiveBusyId = busyId ?? pendingId

  return (
    <section
      aria-label="Compound Learning Queue"
      data-testid="pdlc-compound-queue-panel"
      className="rounded-xl border border-border bg-card p-5 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-0.5">
          <h2 className="text-base font-semibold text-foreground">Compound Learning Queue</h2>
          <p className="text-xs text-muted-foreground">
            Review Stage B1/B2 decisions, resolve rule conflicts, and propose artifact PRs.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter by decision">
          {DECISION_FILTERS.map((filter) => (
            <Button
              key={filter}
              type="button"
              size="sm"
              variant={decisionFilter === filter ? 'default' : 'outline'}
              onClick={() => setDecisionFilter(filter)}
            >
              {filter === 'ALL' ? 'All' : filter}
            </Button>
          ))}
        </div>
      </div>

      {activeError && (
        <p role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 p-2.5 text-xs text-destructive">
          {activeError}
        </p>
      )}

      {filtered.length === 0 ? (
        <p data-testid="pdlc-compound-queue-empty" className="text-sm text-muted-foreground">
          No compound learnings match the current view.
        </p>
      ) : (
        <div className="space-y-3">
          {filtered.map((item) => (
            <CompoundQueueCard
              key={item.id}
              item={item}
              busy={effectiveBusyId === item.id}
              onApproveSupersede={handleApproveSupersede}
              onProposePr={handleProposePr}
              onReject={handleReject}
              onLoadDrill={handleLoadDrill}
            />
          ))}
        </div>
      )}
    </section>
  )
}
