'use client'

import { useState, type FormEvent } from 'react'
import Link from 'next/link'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import {
  linkPdlcReleaseIncident,
  startPdlcRelease,
  unlinkPdlcReleaseIncident,
  type PdlcAlertRulesInfo,
  type PdlcChangeProof,
  type PdlcIncidentLinkRecord,
  type PdlcProvenanceInfo,
  type PdlcReleaseRecord,
} from '@/lib/api/pdlc'
import { formatImageRefWithoutDigest, formatUtcTimestamp } from './pdlc-change-proof-helpers'

const DIGEST_PATTERN = /^sha256:[0-9a-f]{64}$/i
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

function extractReleaseError(err: unknown, fallback: string): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: unknown }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return fallback
}

function alertRulesBadge(info: PdlcAlertRulesInfo): { label: string; status: StatusVariant } {
  if (info.outcome === 'could not check') return { label: 'Could not check', status: 'warning' }
  if (info.passed === false || info.outcome === 'failed' || info.state === 'failed' || Boolean(info.error)) {
    return { label: 'Failed', status: 'error' }
  }
  if (info.skipped || info.outcome === 'skipped') return { label: 'Skipped', status: 'neutral' }
  if (info.passed === true || info.outcome === 'passed') return { label: 'Passed', status: 'success' }
  return { label: info.state || 'Pending', status: 'neutral' }
}

function provenanceBadge(prov: PdlcProvenanceInfo): { label: string; status: StatusVariant } {
  if (prov.verified === false || prov.state === 'failed' || Boolean(prov.error)) {
    return { label: 'Refused', status: 'error' }
  }
  if (prov.verified === true) return { label: 'Verified', status: 'success' }
  return { label: 'Pending', status: 'neutral' }
}

function releaseStatusBadge(rel: PdlcReleaseRecord): { label: string; status: StatusVariant } {
  const proposalState = rel.proposal?.state ?? ''
  const rollbackState = rel.rollback?.state ?? ''
  if (rel.status === 'rolled_back' || rollbackState === 'verified' || proposalState === 'rolled_back') {
    return { label: 'Rolled back', status: 'warning' }
  }
  if (proposalState === 'rollback_blocked' || rollbackState === 'rollback_blocked') {
    return { label: 'Rollback blocked', status: 'error' }
  }
  if (proposalState === 'refused') return { label: 'Refused', status: 'error' }
  if (rel.status === 'failed' || proposalState === 'declined' || proposalState === 'expired') {
    return { label: 'Failed', status: 'error' }
  }
  if (proposalState === 'verified' || rel.status === 'released') {
    return { label: 'Verified', status: 'success' }
  }
  if (rel.status === 'verifying') {
    return { label: 'Verifying', status: 'info' }
  }
  if (rel.status === 'watching' || proposalState === 'applied' || proposalState === 'held') {
    return { label: 'Watching', status: 'info' }
  }
  if (rel.status === 'releasing' || proposalState === 'signed' || proposalState === 'applying' || proposalState === 'rolling_back') {
    return { label: 'Releasing', status: 'info' }
  }
  if (rel.status === 'awaiting_approval' || proposalState === 'drafted') {
    return { label: 'Awaiting signatures', status: 'info' }
  }
  return { label: 'Pending', status: 'neutral' }
}

const ACT_ROLES: ReadonlySet<string> = new Set(['owner', 'admin', 'editor'])

function useCanActPdlc(): boolean {
  const wsCtx = useWorkspaceOptional()
  if (!wsCtx?.workspace) return true
  return ACT_ROLES.has(wsCtx.workspace.role)
}

/** US-304: Alert rules & runbook verification proof card. */
export function AlertRulesProofCard({ proof }: { proof: PdlcChangeProof }) {
  const info = proof.alert_rules
  if (!info) return null
  const hasContent =
    Boolean(info.state) ||
    Boolean(info.outcome) ||
    info.passed !== null ||
    info.skipped !== null ||
    Boolean(info.why) ||
    Boolean(info.error)
  if (!hasContent) return null

  const badge = alertRulesBadge(info)
  const failed =
    info.passed === false ||
    info.outcome === 'failed' ||
    info.outcome === 'could not check' ||
    info.state === 'failed' ||
    Boolean(info.error)

  return (
    <section
      aria-label="Alert rules verification"
      data-testid="pdlc-alert-rules-section"
      className="rounded-xl border border-border bg-card p-5 space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Alert rules &amp; runbook check</h2>
        <StatusBadge status={badge.status}>{badge.label}</StatusBadge>
      </div>

      <dl className="grid gap-3 text-sm sm:grid-cols-3">
        <div>
          <dt className="text-xs text-muted-foreground">Rules checked</dt>
          <dd className="text-foreground">
            {info.rules_checked !== null && info.rules_checked !== undefined ? String(info.rules_checked) : '—'}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-muted-foreground">Alert tests run</dt>
          <dd className="text-foreground">
            {info.tests_run !== null && info.tests_run !== undefined ? String(info.tests_run) : '—'}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-muted-foreground">Runbook</dt>
          <dd className="text-foreground">
            {info.runbook_found === true ? 'Found' : info.runbook_found === false ? 'Missing' : '—'}
          </dd>
        </div>
      </dl>

      {info.why && <p className="text-xs text-muted-foreground">{info.why}</p>}
      {info.error && (
        <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-xs text-destructive">
          {info.error}
        </p>
      )}
      {failed && info.log && (
        <details className="rounded-lg border border-border bg-background p-3">
          <summary className="cursor-pointer text-xs font-medium text-foreground">Bounded alert check log</summary>
          <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-muted-foreground">
            {info.log}
          </pre>
        </details>
      )}
    </section>
  )
}

/** US-301: Cryptographic signed build provenance verification card (fail-closed). */
export function SignedBuildProvenanceCard({ proof }: { proof: PdlcChangeProof }) {
  const prov = proof.provenance
  if (!prov) return null

  const badge = provenanceBadge(prov)
  const verifiedBy = prov.verified_by || prov.mode || null
  const refusalReason = prov.reason || prov.why || prov.error || null
  const isRefused = badge.status === 'error'

  return (
    <section
      aria-label="Signed build provenance"
      data-testid="pdlc-provenance-section"
      className="rounded-xl border border-border bg-card p-5 space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Signed build provenance</h2>
        <StatusBadge status={badge.status}>{badge.label}</StatusBadge>
      </div>

      {isRefused && refusalReason && (
        <p
          role="alert"
          className="rounded-lg border border-destructive/30 bg-destructive/10 p-3 text-xs text-destructive"
        >
          {refusalReason}
        </p>
      )}

      <dl className="grid gap-3 text-xs sm:grid-cols-2 xl:grid-cols-1">
        {prov.digest && (
          <div className="sm:col-span-2 xl:col-span-1">
            <dt className="text-muted-foreground">{badge.status === 'success' ? 'Verified digest' : 'Artifact digest'}</dt>
            <dd className="font-mono break-all text-foreground">{prov.digest}</dd>
          </div>
        )}
        {prov.image_ref && (
          <div className="sm:col-span-2 xl:col-span-1">
            <dt className="text-muted-foreground">Image reference</dt>
            <dd className="font-mono break-all text-foreground" title={prov.image_ref}>
              {formatImageRefWithoutDigest(prov.image_ref, prov.digest)}
            </dd>
          </div>
        )}
        {verifiedBy && (
          <div>
            <dt className="text-muted-foreground">{badge.status === 'success' ? 'Verified by' : 'Verification mode'}</dt>
            <dd className="font-mono text-foreground">{verifiedBy}</dd>
          </div>
        )}
        {prov.predicate_type && (
          <div>
            <dt className="text-muted-foreground">Predicate type</dt>
            <dd className="font-mono break-all text-foreground">{prov.predicate_type}</dd>
          </div>
        )}
        {prov.builder_id && (
          <div>
            <dt className="text-muted-foreground">Builder ID</dt>
            <dd className="font-mono break-all text-foreground">{prov.builder_id}</dd>
          </div>
        )}
        {prov.workflow_ref && (
          <div>
            <dt className="text-muted-foreground">Workflow ref</dt>
            <dd className="font-mono break-all text-foreground">{prov.workflow_ref}</dd>
          </div>
        )}
        {prov.issuer && (
          <div>
            <dt className="text-muted-foreground">OIDC issuer</dt>
            <dd className="font-mono break-all text-foreground">{prov.issuer}</dd>
          </div>
        )}
      </dl>
    </section>
  )
}

function ReleaseRecordItem({ rel, currentRunId }: { rel: PdlcReleaseRecord; currentRunId: string }) {
  const badge = releaseStatusBadge(rel)
  const displayImageRef = rel.image_ref ? formatImageRefWithoutDigest(rel.image_ref, rel.image_digest) : null
  return (
    <li className="rounded-lg border border-border p-3.5 space-y-2 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <StatusBadge status={badge.status} className="shrink-0">{badge.label}</StatusBadge>
          <span
            className="min-w-0 truncate font-mono text-foreground"
            title={rel.image_digest}
            data-digest={rel.image_digest}
          >
            {rel.image_digest}
          </span>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {rel.release_run_id && rel.release_run_id !== currentRunId && (
            <Link
              href={`/pdlc/changes/${encodeURIComponent(rel.release_run_id)}`}
              className="underline underline-offset-2 text-foreground"
            >
              Release run
            </Link>
          )}
          {rel.source_run_id && rel.source_run_id !== currentRunId && (
            <Link
              href={`/pdlc/changes/${encodeURIComponent(rel.source_run_id)}`}
              className="underline underline-offset-2 text-foreground"
            >
              Source change proof
            </Link>
          )}
        </div>
      </div>

      {displayImageRef && (
        <p className="font-mono break-all text-muted-foreground" title={rel.image_ref ?? undefined}>
          Image: {displayImageRef}
        </p>
      )}

      <div className="flex flex-wrap gap-x-4 gap-y-1 text-muted-foreground">
        <span>
          Signed by: <strong className="text-foreground">{rel.signed_by.length > 0 ? rel.signed_by.join(', ') : 'Pending'}</strong>
        </span>
        {rel.released_at && (
          <span>
            Released:{' '}
            <time dateTime={rel.released_at} title={rel.released_at}>
              {formatUtcTimestamp(rel.released_at)}
            </time>
          </span>
        )}
        {rel.rolled_back_at && (
          <span>
            Rolled back:{' '}
            <time dateTime={rel.rolled_back_at} title={rel.rolled_back_at}>
              {formatUtcTimestamp(rel.rolled_back_at)}
            </time>
          </span>
        )}
      </div>

      {rel.proposal?.outcome_detail && badge.status === 'error' && (
        <p role="alert" className="text-destructive">{rel.proposal.outcome_detail}</p>
      )}

      {(rel.rollback || rel.rollback_proposal_id) && (
        <div className="rounded-md border border-warning/40 bg-warning/10 p-2 text-foreground space-y-0.5">
          <p className="font-medium">
            Rollback proposal: {rel.rollback?.state ?? 'linked'}
            {rel.rollback?.executor_id ? ` · ${rel.rollback.executor_id}` : ''}
          </p>
          {rel.rollback?.signed_by && rel.rollback.signed_by.length > 0 && (
            <p className="text-muted-foreground">Rollback signed by: {rel.rollback.signed_by.join(', ')}</p>
          )}
          {rel.rollback?.outcome_detail && (
            <p className="text-muted-foreground">{rel.rollback.outcome_detail}</p>
          )}
        </div>
      )}
    </li>
  )
}

function StartReleaseForm({
  proof,
  onReleaseStarted,
  onRefresh,
}: {
  proof: PdlcChangeProof
  onReleaseStarted?: (nextProof: PdlcChangeProof) => void
  onRefresh?: () => void
}) {
  const prefill = proof.container_build?.digest && DIGEST_PATTERN.test(proof.container_build.digest)
    ? proof.container_build.digest
    : ''
  const [digest, setDigest] = useState(prefill)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    const cleanDigest = digest.trim().toLowerCase()
    if (!DIGEST_PATTERN.test(cleanDigest)) {
      setError('Enter a valid artifact digest matching sha256:<64-hex>.')
      return
    }
    setSubmitting(true)
    setError(null)
    setNotice(null)
    try {
      const next = await startPdlcRelease(proof.run_id, {
        digest: cleanDigest,
        app_id: proof.app?.id,
        commit: proof.merge?.sha || proof.commit || undefined,
      })
      setNotice(`Signed release run ${next.run_id} started.`)
      if (onReleaseStarted) {
        onReleaseStarted(next)
      } else {
        onRefresh?.()
      }
    } catch (err) {
      setError(extractReleaseError(err, 'Could not start signed release.'))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      aria-label="Release this build"
      className="rounded-lg border border-border bg-background p-3.5 space-y-2.5"
    >
      <div className="space-y-0.5">
        <p className="text-xs font-semibold text-foreground">Release this build</p>
        <p className="text-xs text-muted-foreground">
          Verify CI provenance for the exact digest and open a signed PRD-316 release change.
        </p>
      </div>
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end xl:flex-col xl:items-stretch">
        <div className="flex-1 space-y-1">
          <Label htmlFor={`pdlc-release-digest-${proof.run_id}`}>CI artifact digest (sha256)</Label>
          <Input
            id={`pdlc-release-digest-${proof.run_id}`}
            className="font-mono text-xs"
            placeholder="sha256:0123...abcd"
            value={digest}
            onChange={(e) => setDigest(e.target.value)}
            disabled={submitting}
          />
        </div>
        <Button type="submit" size="sm" disabled={submitting}>
          {submitting ? 'Starting...' : 'Start signed release'}
        </Button>
      </div>
      {notice && <p role="status" className="text-xs text-muted-foreground">{notice}</p>}
      {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
    </form>
  )
}

/** US-302 / US-303: Signed releases, PRD-316 rollback tracking, and "Release this build" trigger. */
export function ReleaseAndRollbackCard({
  proof,
  onRefresh,
  onReleaseStarted,
}: {
  proof: PdlcChangeProof
  onRefresh?: () => void
  onReleaseStarted?: (nextProof: PdlcChangeProof) => void
}) {
  const canAct = useCanActPdlc()
  const releases = proof.releases ?? []
  const canTriggerRelease =
    canAct &&
    proof.workflow_kind !== 'release_build' &&
    proof.state === 'finished' &&
    Boolean(proof.app)

  if (releases.length === 0 && !canTriggerRelease) return null

  return (
    <section
      id="pdlc-releases"
      aria-label="Signed releases and rollback"
      data-testid="pdlc-releases-section"
      className="scroll-mt-6 rounded-xl border border-border bg-card p-5 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Signed releases &amp; rollback</h2>
        <StatusBadge status={releases.length > 0 ? 'info' : 'neutral'}>
          {releases.length === 1 ? '1 release' : `${releases.length} releases`}
        </StatusBadge>
      </div>

      {releases.length > 0 ? (
        <ul className="space-y-2.5">
          {releases.map((rel) => (
            <ReleaseRecordItem key={rel.id} rel={rel} currentRunId={proof.run_id} />
          ))}
        </ul>
      ) : (
        <p className="text-xs text-muted-foreground">No signed releases recorded for this change yet.</p>
      )}

      {canTriggerRelease && (
        <StartReleaseForm
          proof={proof}
          onReleaseStarted={onReleaseStarted}
          onRefresh={onRefresh}
        />
      )}
    </section>
  )
}

function IncidentRow({
  item,
  canAct,
  unlinking,
  onUnlink,
}: {
  item: PdlcIncidentLinkRecord
  canAct: boolean
  unlinking: boolean
  onUnlink: (item: PdlcIncidentLinkRecord) => void
}) {
  return (
    <li className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border p-3 text-xs">
      <div className="min-w-0 space-y-1">
        <div className="flex flex-wrap items-center gap-2">
          {item.incident_room_id ? (
            <Link
              href={`/rooms/${encodeURIComponent(item.incident_room_id)}`}
              className="font-medium underline underline-offset-2 text-foreground"
            >
              {item.room_title || `Room ${item.incident_room_id.slice(0, 8)}`}
            </Link>
          ) : item.incident_task_id !== null ? (
            <Link
              href={`/command-center/board?task_id=${item.incident_task_id}`}
              className="font-medium underline underline-offset-2 text-foreground"
            >
              {item.task_title ? `#${item.incident_task_id} ${item.task_title}` : `Ticket #${item.incident_task_id}`}
            </Link>
          ) : (
            <span className="font-medium text-foreground">Linked incident</span>
          )}
          <StatusBadge status={item.link_kind === 'auto' ? 'info' : 'neutral'}>
            {item.link_kind === 'auto' ? 'Auto' : 'Manual'}
          </StatusBadge>
          {item.task_status && <StatusBadge status="neutral">{item.task_status}</StatusBadge>}
        </div>
        {item.match_reason && (
          <p className="text-muted-foreground">Reason: {item.match_reason}</p>
        )}
      </div>

      {canAct && (
        <Button
          size="sm"
          variant="outline"
          disabled={unlinking}
          aria-label={`Unlink incident ${item.room_title || item.task_title || item.link_id}`}
          onClick={() => onUnlink(item)}
        >
          {unlinking ? 'Unlinking...' : 'Unlink'}
        </Button>
      )}
    </li>
  )
}

type LinkIncidentBody = { incident_room_id?: string; incident_task_id?: number; match_reason?: string }

function buildLinkIncidentBody(
  targetType: 'ticket' | 'room',
  targetValue: string,
  matchReason: string,
): { body?: LinkIncidentBody; error?: string } {
  const raw = targetValue.trim()
  let body: LinkIncidentBody
  if (targetType === 'ticket') {
    const cleanNum = raw.replace(/^#/, '')
    const parsedId = Number(cleanNum)
    if (!/^\d+$/.test(cleanNum) || !Number.isSafeInteger(parsedId) || parsedId < 1) {
      return { error: 'Enter a valid positive ticket ID (e.g. 42 or #42).' }
    }
    body = { incident_task_id: parsedId }
  } else {
    if (!UUID_PATTERN.test(raw)) {
      return { error: 'Enter a valid incident room UUID.' }
    }
    body = { incident_room_id: raw }
  }
  if (matchReason.trim()) body.match_reason = matchReason.trim()
  return { body }
}

function LinkIncidentForm({
  runId,
  releases,
  onError,
  onLinked,
}: {
  runId: string
  releases: readonly PdlcReleaseRecord[]
  onError: (msg: string | null) => void
  onLinked?: () => void
}) {
  const [targetType, setTargetType] = useState<'ticket' | 'room'>('ticket')
  const [targetValue, setTargetValue] = useState('')
  const [matchReason, setMatchReason] = useState('')
  const [selectedReleaseId, setSelectedReleaseId] = useState('')
  const [busy, setBusy] = useState(false)
  const effectiveReleaseId = selectedReleaseId || releases[0]?.id || ''

  const handleLink = async (event: FormEvent) => {
    event.preventDefault()
    if (!effectiveReleaseId) {
      onError('Select a release to link this incident to.')
      return
    }
    const { body, error } = buildLinkIncidentBody(targetType, targetValue, matchReason)
    if (error || !body) {
      onError(error ?? 'Invalid incident target.')
      return
    }
    setBusy(true)
    onError(null)
    try {
      await linkPdlcReleaseIncident(effectiveReleaseId, body)
      setTargetValue('')
      setMatchReason('')
      onLinked?.()
    } catch (err) {
      onError(extractReleaseError(err, 'Could not link incident.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void handleLink(e)}
      aria-label="Link incident"
      className="rounded-lg border border-border bg-background p-3.5 space-y-2.5"
    >
      <p className="text-xs font-semibold text-foreground">Link incident</p>
      <div className="grid gap-2.5 sm:grid-cols-2 xl:grid-cols-1">
        {releases.length > 1 && (
          <div className="space-y-1 sm:col-span-2 xl:col-span-1">
            <Label htmlFor={`pdlc-inc-rel-${runId}`}>Release</Label>
            <select
              id={`pdlc-inc-rel-${runId}`}
              className="h-9 w-full rounded-md border border-input bg-background px-2.5 text-xs text-foreground"
              value={effectiveReleaseId}
              onChange={(e) => setSelectedReleaseId(e.target.value)}
              disabled={busy}
            >
              {releases.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.image_digest.slice(0, 19)} ({r.status})
                </option>
              ))}
            </select>
          </div>
        )}
        <div className="space-y-1">
          <Label htmlFor={`pdlc-inc-kind-${runId}`}>Target</Label>
          <select
            id={`pdlc-inc-kind-${runId}`}
            className="h-9 w-full rounded-md border border-input bg-background px-2.5 text-xs text-foreground"
            value={targetType}
            onChange={(e) => {
              setTargetType(e.target.value as 'ticket' | 'room')
              setTargetValue('')
            }}
            disabled={busy}
          >
            <option value="ticket">Incident ticket ID</option>
            <option value="room">Incident room ID</option>
          </select>
        </div>
        <div className="space-y-1">
          <Label htmlFor={`pdlc-inc-target-${runId}`}>
            {targetType === 'ticket' ? 'Ticket ID' : 'Room UUID'}
          </Label>
          <Input
            id={`pdlc-inc-target-${runId}`}
            className="h-9 text-xs"
            placeholder={targetType === 'ticket' ? '42 or #42' : '00000000-0000-...'}
            value={targetValue}
            onChange={(e) => setTargetValue(e.target.value)}
            disabled={busy}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor={`pdlc-inc-reason-${runId}`}>Reason (optional)</Label>
          <Input
            id={`pdlc-inc-reason-${runId}`}
            className="h-9 text-xs"
            placeholder="Error spike after rollout"
            value={matchReason}
            onChange={(e) => setMatchReason(e.target.value)}
            disabled={busy}
          />
        </div>
        <Button type="submit" size="sm" disabled={busy}>
          {busy ? 'Linking...' : 'Link incident'}
        </Button>
      </div>
    </form>
  )
}

/** US-303: Linked incidents (auto & manual) with link/unlink controls. */
export function LinkedIncidentsCard({
  proof,
  onRefresh,
}: {
  proof: PdlcChangeProof
  onRefresh?: () => void
}) {
  const canAct = useCanActPdlc()
  const releases = proof.releases ?? []
  const incidents = proof.incidents ?? []
  const [unlinkingId, setUnlinkingId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  if (incidents.length === 0 && releases.length === 0) return null

  const handleUnlink = async (item: PdlcIncidentLinkRecord) => {
    setUnlinkingId(item.link_id)
    setError(null)
    try {
      await unlinkPdlcReleaseIncident(item.release_id, item.link_id)
      onRefresh?.()
    } catch (err) {
      setError(extractReleaseError(err, 'Could not unlink incident.'))
    } finally {
      setUnlinkingId(null)
    }
  }

  return (
    <section
      id="pdlc-incidents"
      aria-label="Linked incidents"
      data-testid="pdlc-incidents-section"
      className="scroll-mt-6 rounded-xl border border-border bg-card p-5 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-foreground">Linked incidents</h2>
        <StatusBadge status={incidents.length > 0 ? 'warning' : 'neutral'}>
          {incidents.length === 1 ? '1 incident' : `${incidents.length} incidents`}
        </StatusBadge>
      </div>

      {incidents.length > 0 ? (
        <ul className="space-y-2">
          {incidents.map((item) => (
            <IncidentRow
              key={item.link_id}
              item={item}
              canAct={canAct}
              unlinking={unlinkingId === item.link_id}
              onUnlink={(inc) => void handleUnlink(inc)}
            />
          ))}
        </ul>
      ) : (
        <p className="text-xs text-muted-foreground">No incidents linked to this release yet.</p>
      )}

      {error && <p role="alert" className="text-xs text-destructive">{error}</p>}

      {canAct && releases.length > 0 && (
        <LinkIncidentForm
          runId={proof.run_id}
          releases={releases}
          onError={setError}
          onLinked={onRefresh}
        />
      )}
    </section>
  )
}
