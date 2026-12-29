'use client'

import { useState } from 'react'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { PdlcAcademyDrill, PdlcCompoundDecision, PdlcCompoundLearning } from '@/lib/api/pdlc-compound'

const DECISION_VARIANT: Record<PdlcCompoundDecision, StatusVariant> = {
  ACCEPT: 'success',
  SUPERSEDE_REQUIRED: 'warning',
  HOLD_FOR_HUMAN: 'info',
  REJECT: 'error',
}

function formatStageBLabel(item: PdlcCompoundLearning): string {
  const b1 = item.stage_b1_decision ?? '—'
  const nli = item.stage_b2_nli
  if (typeof nli === 'string' && nli.trim()) return `B1:${b1} · B2:${nli}`
  if (nli && typeof nli === 'object') {
    return `B1:${b1} · B2:${String(nli.label ?? nli.verdict ?? nli.decision ?? 'checked')}`
  }
  return `B1:${b1}`
}

function stageBVariant(item: PdlcCompoundLearning): StatusVariant {
  if (item.decision === 'ACCEPT') return 'success'
  if (item.decision === 'SUPERSEDE_REQUIRED') return 'warning'
  if (item.decision === 'REJECT') return 'error'
  return 'neutral'
}

export function isProposePrDisabled(item: PdlcCompoundLearning, busy: boolean): boolean {
  if (busy) return true
  if (item.decision === 'SUPERSEDE_REQUIRED' && item.supersede_approval_grant_id == null) return true
  return item.decision === 'REJECT' || item.status === 'rejected'
}

function ConflictStaleBanner({ item }: { item: PdlcCompoundLearning }) {
  const hasConflicts = item.conflicting_rule_ids.length > 0
  const hasStale = item.stale_paths.length > 0
  if (!hasConflicts && !hasStale) return null
  const tone = hasConflicts ? 'border-destructive/40 bg-destructive/10' : 'border-warning/40 bg-warning/10'
  return (
    <div
      role="alert"
      data-testid={`compound-warning-${item.id}`}
      className={`rounded-lg border p-2.5 text-xs text-foreground space-y-1 ${tone}`}
    >
      {hasConflicts && (
        <p>
          <span className="font-semibold">Conflicting rules:</span>{' '}
          <span className="font-mono">{item.conflicting_rule_ids.join(', ')}</span>
        </p>
      )}
      {hasStale && (
        <p>
          <span className="font-semibold">Stale paths:</span>{' '}
          <span className="font-mono">{item.stale_paths.join(', ')}</span>
        </p>
      )}
    </div>
  )
}

function DrillPreviewSection({
  item,
  onLoadDrill,
}: {
  item: PdlcCompoundLearning
  onLoadDrill: (learningId: string) => Promise<PdlcAcademyDrill>
}) {
  const [open, setOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [drill, setDrill] = useState<PdlcAcademyDrill | null>(item.academy_drill)
  const [error, setError] = useState<string | null>(null)

  const handleToggle = async () => {
    if (open) return setOpen(false)
    setOpen(true)
    if (drill) return
    setLoading(true)
    setError(null)
    try {
      setDrill(await onLoadDrill(item.id))
    } catch {
      setError('Could not load academy_drill@1 preview.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-2">
      <Button
        type="button"
        variant="outline"
        size="sm"
        data-testid={`compound-drill-toggle-${item.id}`}
        onClick={() => void handleToggle()}
      >
        {open ? 'Hide academy drill' : 'Preview academy drill'}
      </Button>
      {open && (
        <div
          data-testid={`compound-drill-preview-${item.id}`}
          className="rounded-lg border border-border bg-background/60 p-3 text-xs space-y-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono font-semibold text-foreground">{drill?.schema_version || 'academy_drill@1'}</span>
            {drill && (
              <span className="font-mono text-[11px] text-muted-foreground">
                {drill.drill_id} · {drill.difficulty}
              </span>
            )}
          </div>
          {loading && <p className="text-muted-foreground">Loading drill preview…</p>}
          {error && <p role="alert" className="text-destructive">{error}</p>}
          {!loading && !error && drill && (
            <dl className="space-y-1 text-xs">
              <div><dt className="font-medium text-muted-foreground">Scenario</dt><dd className="text-foreground">{drill.prompt_scenario}</dd></div>
              <div><dt className="font-medium text-muted-foreground">Expected decision</dt><dd className="text-foreground">{drill.expected_decision}</dd></div>
              <div><dt className="font-medium text-muted-foreground">Misconception tested</dt><dd className="text-foreground">{drill.misconception_tested}</dd></div>
              <div><dt className="font-medium text-muted-foreground">Regression test</dt><dd className="font-mono text-foreground">{drill.regression_test_path}</dd></div>
            </dl>
          )}
        </div>
      )}
    </div>
  )
}

export interface CompoundQueueCardProps {
  item: PdlcCompoundLearning
  busy: boolean
  onApproveSupersede: (learningId: string, reason: string) => void | Promise<unknown>
  onProposePr: (learningId: string) => void | Promise<unknown>
  onReject: (learningId: string, reason: string) => void | Promise<unknown>
  onLoadDrill: (learningId: string) => Promise<PdlcAcademyDrill>
}

export function CompoundQueueCard({
  item,
  busy,
  onApproveSupersede,
  onProposePr,
  onReject,
  onLoadDrill,
}: CompoundQueueCardProps) {
  const [reason, setReason] = useState('')
  const [validationError, setValidationError] = useState<string | null>(null)
  const needsSupersede = item.decision === 'SUPERSEDE_REQUIRED' && item.supersede_approval_grant_id == null

  const handleReasonAction = (action: 'supersede' | 'reject') => {
    const trimmed = reason.trim()
    if (!trimmed) {
      setValidationError(
        action === 'supersede' ? 'Provide a reason before approving supersede.' : 'Provide a reason before rejecting.',
      )
      return
    }
    setValidationError(null)
    void (action === 'supersede' ? onApproveSupersede(item.id, trimmed) : onReject(item.id, trimmed))
  }

  return (
    <article
      data-testid={`compound-card-${item.id}`}
      className="rounded-lg border border-border bg-background/60 p-4 space-y-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <h3 className="text-sm font-semibold text-foreground">{item.title}</h3>
          <p className="text-xs font-mono text-muted-foreground">
            {item.kind} · {item.target_artifact} · status: {item.status}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <StatusBadge size="sm" status={DECISION_VARIANT[item.decision] ?? 'neutral'}>{item.decision}</StatusBadge>
          <StatusBadge size="sm" status={stageBVariant(item)}>{formatStageBLabel(item)}</StatusBadge>
        </div>
      </div>

      <p className="text-xs text-foreground">{item.statement}</p>
      <ConflictStaleBanner item={item} />

      {(item.patch_diff_sha256 || item.proposed_pr_url) && (
        <div className="flex flex-wrap items-center gap-3 text-xs font-mono text-muted-foreground">
          {item.patch_diff_sha256 && (
            <span data-testid={`compound-sha-${item.id}`}>sha256:{item.patch_diff_sha256.slice(0, 12)}</span>
          )}
          {item.proposed_pr_url && (
            <a href={item.proposed_pr_url} target="_blank" rel="noreferrer" className="text-primary underline underline-offset-2">
              View proposed PR
            </a>
          )}
        </div>
      )}

      {item.has_academy_drill && <DrillPreviewSection item={item} onLoadDrill={onLoadDrill} />}

      <div className="flex flex-col gap-2 border-t border-border pt-3 sm:flex-row sm:items-center">
        <Input
          aria-label={`Reason for ${item.title}`}
          data-testid={`compound-reason-${item.id}`}
          placeholder="Human reason (required for supersede or reject)"
          value={reason}
          onChange={(e) => {
            setReason(e.target.value)
            if (validationError) setValidationError(null)
          }}
          disabled={busy}
          className="h-8 flex-1 text-xs"
        />
        <div className="flex flex-wrap items-center gap-1.5">
          {needsSupersede && (
            <Button type="button" variant="outline" size="sm" disabled={busy} onClick={() => handleReasonAction('supersede')}>
              Approve Supersede
            </Button>
          )}
          <Button type="button" size="sm" disabled={isProposePrDisabled(item, busy)} onClick={() => void onProposePr(item.id)}>
            Propose PR
          </Button>
          <Button type="button" variant="outline" size="sm" disabled={busy || item.status === 'rejected'} onClick={() => handleReasonAction('reject')}>
            Reject
          </Button>
        </div>
      </div>

      {validationError && (
        <p role="alert" data-testid={`compound-validation-${item.id}`} className="text-xs text-destructive">
          {validationError}
        </p>
      )}
    </article>
  )
}
