'use client'

import { useState } from 'react'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { PdlcAcademyDrill, PdlcCompoundDecision, PdlcCompoundLearning } from '@/lib/api/pdlc-compound'
import { useCanActPdlc, useCanManagePdlc } from './pdlc-change-proof-helpers'
import {
  CompoundDiffPreview,
  ConflictStaleBanner,
  DrillPreviewSection,
  formatStageBLabel,
  isSafeHttpUrl,
  stageBVariant,
} from './pdlc-compound-queue-sections'

const DECISION_VARIANT: Record<PdlcCompoundDecision, StatusVariant> = {
  ACCEPT: 'success',
  SUPERSEDE_REQUIRED: 'warning',
  HOLD_FOR_HUMAN: 'info',
  REJECT: 'error',
}

const TERMINAL_STATUSES = new Set(['merged', 'rejected', 'superseded'])

export function canProposePr(item: PdlcCompoundLearning): boolean {
  if (item.decision === 'REJECT' || item.decision === 'HOLD_FOR_HUMAN') return false
  if (TERMINAL_STATUSES.has(item.status)) return false
  if (item.decision === 'SUPERSEDE_REQUIRED' && item.supersede_approval_grant_id == null) return false
  return true
}

export function isProposePrDisabled(item: PdlcCompoundLearning, busy: boolean): boolean {
  return busy || !canProposePr(item)
}

const STATUS_LABELS: Record<string, string> = {
  pending: 'Pending',
  patch_proposed: 'Patch proposed',
  applied_to_memory: 'Applied to memory',
  merged: 'Merged',
  rejected: 'Rejected',
  superseded: 'Superseded',
}

function formatStatusLabel(status: string): string {
  return STATUS_LABELS[status] ?? status.replace(/_/g, ' ')
}

function canSupersedeAction(item: PdlcCompoundLearning): boolean {
  return item.decision === 'SUPERSEDE_REQUIRED' && !TERMINAL_STATUSES.has(item.status)
}

export interface CompoundQueueCardProps {
  item: PdlcCompoundLearning
  busy: boolean
  patchDiff?: string
  onApproveSupersede: (learningId: string, reason: string) => void | Promise<unknown>
  onProposePr: (learningId: string) => void | Promise<unknown>
  onReject: (learningId: string, reason: string) => void | Promise<unknown>
  onLoadDrill: (learningId: string) => Promise<PdlcAcademyDrill>
}

export function CompoundQueueCard({
  item,
  busy,
  patchDiff,
  onApproveSupersede,
  onProposePr,
  onReject,
  onLoadDrill,
}: CompoundQueueCardProps) {
  const canAct = useCanActPdlc()
  const canManage = useCanManagePdlc()
  const [reason, setReason] = useState('')
  const [validationError, setValidationError] = useState<string | null>(null)
  const showSupersede = canSupersedeAction(item)
  const supersedeLabel = item.supersede_approval_grant_id == null ? 'Approve Supersede' : 'Renew Supersede'
  const safePrUrl = isSafeHttpUrl(item.proposed_pr_url) ? item.proposed_pr_url : null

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
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-1">
          <h3 className="text-sm font-semibold text-foreground">{item.title}</h3>
          <div className="flex flex-wrap items-center gap-1.5 text-xs font-mono text-muted-foreground">
            <span className="rounded border border-border bg-muted/40 px-1.5 py-0.5 text-[11px] text-foreground">
              {item.kind}
            </span>
            <span>·</span>
            <span>{item.target_artifact}</span>
            <span>·</span>
            <span>{formatStatusLabel(item.status)}</span>
          </div>
        </div>
        <div className="flex shrink-0 flex-wrap items-center justify-end gap-1.5">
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
          {safePrUrl ? (
            <a href={safePrUrl} target="_blank" rel="noreferrer" className="text-primary underline underline-offset-2">
              View proposed PR
            </a>
          ) : item.proposed_pr_url ? (
            <span data-testid={`compound-draft-ref-${item.id}`}>Draft: {item.proposed_pr_url}</span>
          ) : null}
        </div>
      )}

      {patchDiff && <CompoundDiffPreview itemId={item.id} patchDiff={patchDiff} />}
      {item.has_academy_drill && <DrillPreviewSection item={item} onLoadDrill={onLoadDrill} />}

      {canAct && <div className="flex flex-col gap-2 border-t border-border pt-3 sm:flex-row sm:items-center">
        <Input
          aria-label={`Reason for ${item.title}`}
          data-testid={`compound-reason-${item.id}`}
          placeholder={showSupersede && canManage ? 'Human reason (required for supersede or reject)' : 'Human reason (required to reject)'}
          value={reason}
          onChange={(e) => {
            setReason(e.target.value)
            if (validationError) setValidationError(null)
          }}
          disabled={busy}
          className="h-8 flex-1 text-xs"
        />
        <div className="flex flex-wrap items-center gap-1.5">
          {showSupersede && canManage && (
            <Button type="button" variant="outline" size="sm" disabled={busy} onClick={() => handleReasonAction('supersede')}>
              {supersedeLabel}
            </Button>
          )}
          <Button type="button" variant="secondary" size="sm" disabled={isProposePrDisabled(item, busy)} onClick={() => void onProposePr(item.id)}>
            Propose PR
          </Button>
          <Button type="button" variant="outline" size="sm" disabled={busy || TERMINAL_STATUSES.has(item.status)} onClick={() => handleReasonAction('reject')}>
            Reject
          </Button>
        </div>
      </div>}

      {validationError && (
        <p role="alert" data-testid={`compound-validation-${item.id}`} className="text-xs text-destructive">
          {validationError}
        </p>
      )}
    </article>
  )
}
