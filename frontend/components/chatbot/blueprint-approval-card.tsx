'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — Unified pre-production approval card (`blueprint_approval@1`).
 * Displays PR/Scorecard attestation, companion workflow metadata, staging proof, prod target,
 * write OAuth requirement prompt, and atomic production approval action.
 */
import { useState } from 'react'
import { AlertTriangle, CheckCircle2, ShieldCheck } from 'lucide-react'

import { StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  approveProdPdlcBlueprint,
  type ApproveProdBlueprintResponse,
  type BlueprintApprovalCardPayload,
} from '@/lib/api/pdlc-blueprints'
import {
  BlueprintWorkflowSummary,
  blueprintStatusVariant,
  extractBlueprintError,
} from './blueprint-approval-summary'

export interface BlueprintApprovalCardProps {
  readonly card: BlueprintApprovalCardPayload
  readonly defaultCommitSha?: string
  readonly defaultSourceRunId?: string
  readonly onApproved?: (result: ApproveProdBlueprintResponse) => void
}

export function BlueprintApprovalCard({
  card,
  defaultCommitSha = '',
  defaultSourceRunId = '',
  onApproved,
}: BlueprintApprovalCardProps) {
  const [imageDigest, setImageDigest] = useState(card.image_digest ?? '')
  const [commitSha, setCommitSha] = useState(defaultCommitSha)
  const [sourceRunId, setSourceRunId] = useState(defaultSourceRunId)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [approved, setApproved] = useState<ApproveProdBlueprintResponse | null>(null)

  const connectNeeded = Boolean(card.connect_app_needed)
  const isAlreadyActive = card.status.toLowerCase() === 'active' || approved !== null

  const handleApprove = async (e: React.FormEvent) => {
    e.preventDefault()
    const cleanDigest = imageDigest.trim()
    const cleanSha = commitSha.trim()
    const cleanRunId = sourceRunId.trim()
    if (!cleanDigest || !cleanSha || !cleanRunId) {
      setError('Image digest, commit SHA, and source run ID are required to approve production.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      const res = await approveProdPdlcBlueprint(card.blueprint_id, {
        image_digest: cleanDigest,
        commit_sha: cleanSha,
        source_run_id: cleanRunId,
        ...(card.approval_grant_id ? { approval_grant_id: card.approval_grant_id } : {}),
        confirm_approve: true,
      })
      setApproved(res)
      onApproved?.(res)
    } catch (err) {
      setError(extractBlueprintError(err, 'Could not approve blueprint for production.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <article
      aria-label={`Blueprint approval: ${card.app_name} (${card.trigger_event})`}
      data-testid="blueprint-approval-card"
      className="rounded-xl border border-border bg-card p-4 space-y-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <p className="text-xs font-mono text-muted-foreground">{card.app_name}</p>
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-foreground">
            <ShieldCheck className="h-4 w-4 text-primary" aria-hidden="true" />
            Unified Production Approval · {card.trigger_event}
          </h3>
        </div>
        <StatusBadge status={blueprintStatusVariant(approved ? 'active' : card.status)}>
          {(approved ? 'active' : card.status).replace(/_/g, ' ')}
        </StatusBadge>
      </div>

      <BlueprintWorkflowSummary card={card} />

      {connectNeeded && (
        <div role="alert" data-testid="blueprint-connect-app-warning" className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs text-foreground">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
          <p>
            Write OAuth authorization (<span className="font-mono">{card.required_scope_tier}</span>) is required for{' '}
            <span className="font-mono">{card.connector_action}</span> before production approval can proceed.
          </p>
        </div>
      )}

      {approved && (
        <div role="status" data-testid="blueprint-approved-status" className="flex items-start gap-2 rounded-lg border border-success/40 bg-success/10 p-3 text-xs text-foreground">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-success" aria-hidden="true" />
          <p>
            Production approved (Grant #{approved.approval_grant_id}) · Workflow{' '}
            <span className="font-mono">{approved.prod_workflow_id}</span> · Secret fingerprint{' '}
            <span className="font-mono">{approved.secret_fingerprint_sha256.slice(0, 12)}…</span>
          </p>
        </div>
      )}

      {!isAlreadyActive && (
        <form onSubmit={(e) => void handleApprove(e)} className="space-y-2 border-t border-border pt-3">
          <div className="grid gap-2 sm:grid-cols-3">
            <Input aria-label={`Blueprint image digest for ${card.blueprint_id}`} className="h-8 font-mono text-xs" placeholder="sha256:…" value={imageDigest} onChange={(e) => setImageDigest(e.target.value)} disabled={busy || connectNeeded} />
            <Input aria-label={`Blueprint commit SHA for ${card.blueprint_id}`} className="h-8 font-mono text-xs" placeholder="40-char commit SHA" value={commitSha} onChange={(e) => setCommitSha(e.target.value)} disabled={busy || connectNeeded} />
            <Input aria-label={`Blueprint source run ID for ${card.blueprint_id}`} className="h-8 font-mono text-xs" placeholder="Source run UUID" value={sourceRunId} onChange={(e) => setSourceRunId(e.target.value)} disabled={busy || connectNeeded} />
          </div>
          {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs text-muted-foreground">
              {card.approval_grant_id ? `Approval Grant #${card.approval_grant_id}` : 'Mints isolated prod HMAC secret & activates prod workflow'}
            </span>
            <Button type="submit" size="sm" data-testid="blueprint-approve-prod-btn" disabled={busy || connectNeeded}>
              {busy ? 'Approving…' : 'Approve for Production'}
            </Button>
          </div>
        </form>
      )}
    </article>
  )
}
