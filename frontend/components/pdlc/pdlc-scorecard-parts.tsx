'use client'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import type {
  PdlcRoutingDecision,
  PdlcTestIntegrityVerdict,
  PdlcVerificationScorecard,
} from '@/lib/api/pdlc-scorecard'

const ROUTING_STYLE: Record<PdlcRoutingDecision, { label: string; status: StatusVariant }> = {
  auto_eligible: { label: 'auto_eligible', status: 'success' },
  single_approver: { label: 'single_approver', status: 'warning' },
  segregated_four_eyes: { label: 'segregated_four_eyes', status: 'error' },
}

const INTEGRITY_STYLE: Record<PdlcTestIntegrityVerdict, StatusVariant> = {
  ALLOW: 'success',
  ESCALATE: 'warning',
  ERROR: 'error',
}

function formatDurationSeconds(value: number | null | undefined): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null
  return `${value.toFixed(1)}s`
}

function formatUsd(value: number | null | undefined): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null
  return `$${value.toFixed(4)}`
}

function riskEscalated(sc: PdlcVerificationScorecard): boolean {
  return Boolean(sc.base_risk_tier && sc.final_risk_tier && sc.base_risk_tier !== sc.final_risk_tier)
}

const UNVERIFIED_SIG_STATUSES = new Set(['key_unknown', 'not_signed', 'unsigned'])

function attestationBadge(scorecard: PdlcVerificationScorecard): { label: string; status: StatusVariant } {
  const att = scorecard.review_attestation
  if (!att.present) return { label: 'missing', status: 'warning' }
  if (att.verified) return { label: 'verified', status: 'success' }
  if (att.digest_valid === false || att.signature_status === 'altered') return { label: 'tampered', status: 'error' }
  if (att.signature_status && UNVERIFIED_SIG_STATUSES.has(att.signature_status)) return { label: 'unverified', status: 'warning' }
  return { label: 'tampered', status: 'error' }
}

/** Header row: routing decision, standing rule opt-in, and risk tier escalation indicator. */
export function ScorecardHeader({ scorecard }: { scorecard: PdlcVerificationScorecard }) {
  const routing = ROUTING_STYLE[scorecard.routing_decision] ?? { label: scorecard.routing_decision, status: 'neutral' as const }
  const escalated = riskEscalated(scorecard)
  const riskLabel = escalated
    ? `${scorecard.base_risk_tier} → ${scorecard.final_risk_tier}`
    : scorecard.final_risk_tier || scorecard.base_risk_tier || 'pending'

  return (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="space-y-0.5">
        <h2 className="text-base font-semibold text-foreground">Verification Scorecard</h2>
        {scorecard.standing_rule_opted_in && (
          <p data-testid="pdlc-scorecard-standing-rule" className="text-xs text-muted-foreground">
            Standing rule: <span className="font-mono text-foreground">{scorecard.standing_rule_name || 'opted in'}</span>
          </p>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        <StatusBadge status={escalated ? 'warning' : 'neutral'}>{riskLabel}</StatusBadge>
        <StatusBadge status={routing.status}>{routing.label}</StatusBadge>
      </div>
    </div>
  )
}

/** Alert banner surfacing merge blocks and risk escalations. */
export function ScorecardAlerts({ scorecard }: { scorecard: PdlcVerificationScorecard }) {
  const hasBlocks = scorecard.merge_blocked
  const hasEscalations = scorecard.escalation_reasons.length > 0
  if (!hasBlocks && !hasEscalations) return null

  const toneClass = hasBlocks ? 'border-destructive/40 bg-destructive/10' : 'border-warning/40 bg-warning/10'

  return (
    <div
      role="alert"
      data-testid="pdlc-scorecard-alert"
      className={`rounded-lg border p-3 text-xs text-foreground space-y-1.5 ${toneClass}`}
    >
      {hasBlocks && (
        <div className="space-y-1">
          <p className="font-semibold">Merge blocked</p>
          {scorecard.block_reasons.length > 0 && (
            <ul className="list-disc pl-4 space-y-0.5">
              {scorecard.block_reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          )}
        </div>
      )}
      {hasEscalations && (
        <div className="space-y-1">
          <p className="font-semibold">Escalation reasons</p>
          <ul className="list-disc pl-4 space-y-0.5">
            {scorecard.escalation_reasons.map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

function AcCoverageCard({ scorecard }: { scorecard: PdlcVerificationScorecard }) {
  const ac = scorecard.ac_coverage
  const hasExpected = ac.expected.length > 0
  const pct = !hasExpected
    ? 'n/a'
    : typeof ac.coverage_ratio === 'number' && Number.isFinite(ac.coverage_ratio)
      ? `${Math.round(ac.coverage_ratio * 100)}%`
      : null
  const badge: StatusVariant = ac.complete ? 'success' : ac.failed.length > 0 ? 'error' : 'warning'

  return (
    <div data-testid="pdlc-scorecard-ac" className="rounded-lg border border-border bg-background/60 p-3 space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">AC Coverage</span>
        <StatusBadge size="sm" status={badge}>{ac.complete ? 'Complete' : 'Incomplete'}</StatusBadge>
      </div>
      <p className="font-mono text-lg font-semibold text-foreground">
        {ac.verified.length}/{ac.expected.length}
        {pct && <span className="ml-2 text-xs font-normal text-muted-foreground">· {pct}</span>}
      </p>
      {ac.missing.length > 0 && (
        <p className="text-[11px] font-mono text-muted-foreground">Missing: {ac.missing.join(', ')}</p>
      )}
      {ac.failed.length > 0 && (
        <p className="text-[11px] font-mono text-destructive">Failed: {ac.failed.join(', ')}</p>
      )}
    </div>
  )
}

function TestIntegrityCard({ scorecard }: { scorecard: PdlcVerificationScorecard }) {
  const ti = scorecard.test_integrity
  const badge = INTEGRITY_STYLE[ti.verdict] ?? 'neutral'
  const codes = ti.finding_codes ?? [] // an older record can lack it, and this card must not take the page down

  return (
    <div data-testid="pdlc-scorecard-sec08" className="rounded-lg border border-border bg-background/60 p-3 space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">SEC-08 Test Integrity</span>
        <StatusBadge size="sm" status={badge}>{ti.verdict}</StatusBadge>
      </div>
      <p className="font-mono text-sm font-semibold text-foreground">
        {ti.passed ? 'Integrity passed' : ti.verdict === 'ERROR' ? 'Check error' : 'Escalated'}
      </p>
      {ti.pr_attempted_harness_override && (
        <p className="text-[11px] text-destructive">Harness override attempted</p>
      )}
      {codes.length > 0 && (
        <p className="text-[11px] font-mono text-muted-foreground">{codes.join(', ')}</p>
      )}
      {ti.verdict === 'ERROR' && (
        <p className="text-[11px] text-muted-foreground">
          Run a sandbox check on the latest PR commit to record SEC-08 integrity evidence.
        </p>
      )}
    </div>
  )
}

function ReviewAttestationCard({ scorecard }: { scorecard: PdlcVerificationScorecard }) {
  const att = scorecard.review_attestation
  const badge = attestationBadge(scorecard)
  const shaPrefix = att.attestation_sha256 ? att.attestation_sha256.slice(0, 12) : null

  return (
    <div data-testid="pdlc-scorecard-attestation" className="rounded-lg border border-border bg-background/60 p-3 space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">Review Attestation</span>
        <StatusBadge size="sm" status={badge.status}>{badge.label}</StatusBadge>
      </div>
      <p className="font-mono text-xs text-foreground">
        {shaPrefix ? `sha256:${shaPrefix}` : 'No attestation digest'}
      </p>
      {att.signature_status && (
        <p className="text-[11px] text-muted-foreground">Signature: {att.signature_status}</p>
      )}
    </div>
  )
}

function SpeedAndCostCard({ scorecard }: { scorecard: PdlcVerificationScorecard }) {
  const speed = formatDurationSeconds(scorecard.speed_to_verified_good_seconds)
  const cost = formatUsd(scorecard.cost_per_verified_task_usd)
  const gaps = scorecard.telemetry_gaps

  return (
    <div data-testid="pdlc-scorecard-speed-cost" className="rounded-lg border border-border bg-background/60 p-3 space-y-1.5">
      <span className="block text-xs font-medium text-muted-foreground">Speed &amp; Cost</span>
      <div className="space-y-1 text-xs">
        <div className="flex items-center justify-between gap-2">
          <span className="text-muted-foreground">Speed</span>
          {speed ? (
            <span className="font-mono font-semibold text-foreground">{speed}</span>
          ) : (
            <StatusBadge size="sm" status="neutral">Unavailable</StatusBadge>
          )}
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-muted-foreground">Cost</span>
          {cost ? (
            <span className="font-mono font-semibold text-foreground">{cost}</span>
          ) : (
            <StatusBadge size="sm" status="neutral">Unavailable</StatusBadge>
          )}
        </div>
      </div>
      {gaps.length > 0 && (
        <details className="pt-1">
          <summary className="cursor-pointer text-[11px] text-muted-foreground hover:text-foreground">
            {`Telemetry incomplete (${gaps.length} ${gaps.length === 1 ? 'field' : 'fields'} missing)`}
          </summary>
          <ul data-testid="pdlc-scorecard-telemetry-gaps" className="mt-1 list-disc pl-4 text-[11px] font-mono text-muted-foreground space-y-0.5">
            {gaps.map((gap) => (
              <li key={gap}>{gap}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

/** Four compact KPI cards summarizing AC coverage, SEC-08 integrity, attestation, and speed/cost. */
export function ScorecardKpiGrid({ scorecard }: { scorecard: PdlcVerificationScorecard }) {
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      <AcCoverageCard scorecard={scorecard} />
      <TestIntegrityCard scorecard={scorecard} />
      <ReviewAttestationCard scorecard={scorecard} />
      <SpeedAndCostCard scorecard={scorecard} />
    </div>
  )
}
