'use client'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import type { PdlcChangeProof, PdlcCheckOutcome, PdlcRiskTier } from '@/lib/api/pdlc'

const UTC_MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'] as const
const DUPLICATE_CHANGED_TESTS_RE = /^changed or removed test file\(s\):/i
const ISO_NAIVE_DATETIME_RE = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$/
const ISO_DATETIME_RE = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?$/i
const ACT_ROLES: ReadonlySet<string> = new Set(['owner', 'admin', 'editor'])

const VERDICT_RISK: Record<PdlcRiskTier, { label: string; status: StatusVariant }> = {
  sensitive: { label: 'Sensitive', status: 'error' },
  standard: { label: 'Standard', status: 'warning' },
  routine: { label: 'Routine', status: 'info' },
}

const VERDICT_CHECK: Record<PdlcCheckOutcome, { label: string; status: StatusVariant }> = {
  passed: { label: 'Passed', status: 'success' },
  'passed (uncounted)': { label: 'Uncounted', status: 'warning' },
  failed: { label: 'Failed', status: 'error' },
  'no tests found': { label: 'No tests', status: 'error' },
  'could not check': { label: 'Not checked', status: 'warning' },
}

/** Whether the current workspace member may perform mutating PDLC release/incident actions. */
export function useCanActPdlc(): boolean {
  const wsCtx = useWorkspaceOptional()
  if (!wsCtx?.workspace) return true
  return ACT_ROLES.has(wsCtx.workspace.role)
}

/** Whether they may do what the server keeps for people who manage the workspace. */
export function useCanManagePdlc(): boolean {
  const role = useWorkspaceOptional()?.workspace?.role
  return role === undefined || role === 'owner' || role === 'admin'
}

/** Format an ISO-8601 timestamp deterministically in UTC (e.g. "Dec 26, 2026, 02:12 UTC"). */
export function formatUtcTimestamp(iso: string | null | undefined): string {
  if (typeof iso !== 'string') return ''
  const trimmed = iso.trim()
  if (!trimmed) return ''
  if (!ISO_DATETIME_RE.test(trimmed)) return iso
  const normalized = ISO_NAIVE_DATETIME_RE.test(trimmed)
    ? `${trimmed.replace(' ', 'T')}Z`
    : trimmed.replace(' ', 'T')
  const date = new Date(normalized)
  if (Number.isNaN(date.getTime())) return iso
  const month = UTC_MONTHS[date.getUTCMonth()]
  const day = date.getUTCDate()
  const year = date.getUTCFullYear()
  const hours = String(date.getUTCHours()).padStart(2, '0')
  const minutes = String(date.getUTCMinutes()).padStart(2, '0')
  return `${month} ${day}, ${year}, ${hours}:${minutes} UTC`
}

/** Strip a redundant trailing `@sha256:...` digest from an image reference when the digest is already shown. */
export function formatImageRefWithoutDigest(imageRef: string, digest?: string | null): string {
  const cleanDigest = digest?.trim()
  if (!cleanDigest) return imageRef
  const suffix = `@${cleanDigest}`
  if (imageRef.toLowerCase().endsWith(suffix.toLowerCase())) {
    const repo = imageRef.slice(0, imageRef.length - suffix.length)
    return repo || imageRef
  }
  return imageRef
}

/** Drop redundant "Changed or removed test file(s): ..." bullets when the structured callout lists those files. */
export function filterDuplicateChangedTestReasons(
  reasons: readonly string[],
  changedTests: readonly string[],
): readonly string[] {
  if (changedTests.length === 0) return reasons
  return reasons.filter((reason) => !DUPLICATE_CHANGED_TESTS_RE.test(reason.trim()))
}

function alertRulesVerdict(info: PdlcChangeProof['alert_rules']): { label: string; status: StatusVariant } {
  if (!info) return { label: 'Pending', status: 'neutral' }
  if (info.outcome === 'could not check') return { label: 'Could not check', status: 'warning' }
  if (info.passed === false || info.outcome === 'failed' || info.state === 'failed' || Boolean(info.error)) {
    return { label: 'Failed', status: 'error' }
  }
  if (info.skipped || info.outcome === 'skipped') return { label: 'Skipped', status: 'neutral' }
  if (info.passed === true || info.outcome === 'passed') return { label: 'Passed', status: 'success' }
  return { label: info.state || 'Pending', status: 'neutral' }
}

function testsVerdict(proof: PdlcChangeProof): { label: string; status: StatusVariant } {
  const check = proof.check
  const outcome = check.outcome
  if (outcome === 'could not check') return VERDICT_CHECK['could not check']
  if (outcome === 'no tests found') return VERDICT_CHECK['no tests found']
  const hardFailed = outcome === 'failed' || check.state === 'failed' || Boolean(check.error)
  if (hardFailed || (check.passed === false && outcome !== 'passed (uncounted)')) {
    if (check.failed_count !== null && check.failed_count > 0) {
      return { label: `${check.failed_count} failed`, status: 'error' }
    }
    return { label: 'Failed', status: 'error' }
  }
  if (outcome === 'passed (uncounted)' || check.counted === false) return VERDICT_CHECK['passed (uncounted)']
  if (outcome === 'passed' && check.tests_run !== null) {
    const failed = check.failed_count ?? 0
    const passed = Math.max(0, check.tests_run - failed)
    return { label: `${passed}/${check.tests_run} passed`, status: 'success' }
  }
  if (outcome) return VERDICT_CHECK[outcome] ?? { label: outcome, status: 'neutral' }
  return { label: check.state || 'Pending', status: 'neutral' }
}

function buildOrProvenanceVerdict(proof: PdlcChangeProof): { label: string; status: StatusVariant } {
  const prov = proof.provenance
  if (prov) {
    if (prov.verified === false || prov.state === 'failed' || Boolean(prov.error)) {
      return { label: 'Provenance refused', status: 'error' }
    }
    if (prov.verified === true) return { label: 'Provenance verified', status: 'success' }
    return { label: 'Provenance pending', status: 'neutral' }
  }
  const build = proof.container_build
  if (build) {
    if (build.outcome === 'could not build') return { label: 'Could not build', status: 'warning' }
    if (build.passed === false || build.outcome === 'failed' || build.state === 'failed' || Boolean(build.error)) {
      return { label: 'Build failed', status: 'error' }
    }
    if (build.skipped || build.outcome === 'skipped') return { label: 'Build skipped', status: 'neutral' }
    if (build.outcome === 'built') return { label: 'Built (unsigned)', status: 'info' }
    if (build.state) return { label: build.state, status: 'neutral' }
  }
  return { label: 'Not built', status: 'neutral' }
}

function VerdictCountCell({
  title,
  href,
  status,
  label,
}: {
  title: string
  href?: string
  status: StatusVariant
  label: string
}) {
  if (href) {
    return (
      <a
        href={href}
        className="group space-y-1 rounded-lg px-1.5 py-0.5 -mx-1.5 -my-0.5 hover:bg-accent/50 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground group-hover:text-foreground">
          {title}
        </p>
        <StatusBadge status={status}>{label}</StatusBadge>
      </a>
    )
  }
  return (
    <div className="space-y-1">
      <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">{title}</p>
      <StatusBadge status={status}>{label}</StatusBadge>
    </div>
  )
}

/** Compact above-the-fold summary strip leading with risk, tests/alerts, provenance/build, releases, and incidents. */
export function ChangeProofVerdictStrip({ proof }: { proof: PdlcChangeProof }) {
  const canAct = useCanActPdlc()
  const isReleaseBuild = proof.workflow_kind === 'release_build'
  const risk = proof.risk.tier
    ? VERDICT_RISK[proof.risk.tier]
    : { label: isReleaseBuild ? 'Release build' : 'Pending', status: 'neutral' as const }
  const secondSlot = isReleaseBuild
    ? { title: 'Alert rules', verdict: alertRulesVerdict(proof.alert_rules) }
    : { title: 'Tests', verdict: testsVerdict(proof) }
  const buildProv = buildOrProvenanceVerdict(proof)
  const releaseCount = proof.releases?.length ?? 0
  const incidentCount = proof.incidents?.length ?? 0
  const canTriggerRelease = canAct && !isReleaseBuild && proof.state === 'finished' && Boolean(proof.app)
  const hasReleasesCard = releaseCount > 0 || canTriggerRelease
  const hasIncidentsCard = incidentCount > 0 || releaseCount > 0

  return (
    <section
      aria-label="Change proof summary"
      data-testid="pdlc-verdict-strip"
      className="grid grid-cols-2 gap-3 rounded-xl border border-border bg-card p-3.5 sm:grid-cols-3 lg:grid-cols-5"
    >
      <div className="space-y-1">
        <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">Risk</p>
        <StatusBadge status={risk.status}>{risk.label}</StatusBadge>
      </div>
      <div className="space-y-1">
        <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">{secondSlot.title}</p>
        <StatusBadge status={secondSlot.verdict.status}>{secondSlot.verdict.label}</StatusBadge>
      </div>
      <div className="space-y-1">
        <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">Build &amp; Provenance</p>
        <StatusBadge status={buildProv.status}>{buildProv.label}</StatusBadge>
      </div>
      <VerdictCountCell
        title="Releases"
        href={hasReleasesCard ? '#pdlc-releases' : undefined}
        status={releaseCount > 0 ? 'info' : 'neutral'}
        label={releaseCount === 1 ? '1 release' : `${releaseCount} releases`}
      />
      <VerdictCountCell
        title="Incidents"
        href={hasIncidentsCard ? '#pdlc-incidents' : undefined}
        status={incidentCount > 0 ? 'warning' : 'neutral'}
        label={incidentCount === 1 ? '1 incident' : `${incidentCount} incidents`}
      />
    </section>
  )
}
