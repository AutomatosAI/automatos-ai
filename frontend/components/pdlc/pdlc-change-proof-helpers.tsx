'use client'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import type { PdlcChangeProof, PdlcCheckOutcome, PdlcRiskTier } from '@/lib/api/pdlc'

const UTC_MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'] as const
const DUPLICATE_CHANGED_TESTS_RE = /^changed or removed test file\(s\):/i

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

/** Format an ISO-8601 timestamp deterministically in UTC (e.g. "Dec 26, 2026, 02:12 UTC"). */
export function formatUtcTimestamp(iso: string): string {
  const date = new Date(iso)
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

function testsVerdict(proof: PdlcChangeProof): { label: string; status: StatusVariant } {
  const outcome = proof.check.outcome
  if (outcome === 'passed' && proof.check.counted !== false && proof.check.tests_run !== null) {
    const failed = proof.check.failed_count ?? 0
    const passed = Math.max(0, proof.check.tests_run - failed)
    return { label: `${passed}/${proof.check.tests_run} passed`, status: 'success' }
  }
  if (outcome === 'failed' && proof.check.failed_count !== null) {
    return { label: `${proof.check.failed_count} failed`, status: 'error' }
  }
  if (outcome) return VERDICT_CHECK[outcome]
  return { label: proof.check.state || 'Pending', status: 'neutral' }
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
    if (build.outcome === 'built') return { label: 'Built (unsigned)', status: 'info' }
    if (build.outcome === 'failed') return { label: 'Build failed', status: 'error' }
    if (build.outcome === 'could not build') return { label: 'Could not build', status: 'warning' }
    if (build.outcome === 'skipped') return { label: 'Build skipped', status: 'neutral' }
  }
  return { label: 'Not built', status: 'neutral' }
}

/** Compact above-the-fold summary strip leading with risk, tests, provenance/build, releases, and incidents. */
export function ChangeProofVerdictStrip({ proof }: { proof: PdlcChangeProof }) {
  const risk = proof.risk.tier
    ? VERDICT_RISK[proof.risk.tier]
    : { label: proof.workflow_kind === 'release_build' ? 'Release build' : 'Pending', status: 'neutral' as const }
  const tests = testsVerdict(proof)
  const buildProv = buildOrProvenanceVerdict(proof)
  const releaseCount = proof.releases?.length ?? 0
  const incidentCount = proof.incidents?.length ?? 0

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
        <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">Tests</p>
        <StatusBadge status={tests.status}>{tests.label}</StatusBadge>
      </div>
      <div className="space-y-1">
        <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">Build &amp; Provenance</p>
        <StatusBadge status={buildProv.status}>{buildProv.label}</StatusBadge>
      </div>
      <a
        href="#pdlc-releases"
        className="group space-y-1 rounded-lg px-1.5 py-0.5 -mx-1.5 -my-0.5 hover:bg-accent/50 transition-colors"
      >
        <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground group-hover:text-foreground">
          Releases
        </p>
        <StatusBadge status={releaseCount > 0 ? 'info' : 'neutral'}>
          {releaseCount === 1 ? '1 release' : `${releaseCount} releases`}
        </StatusBadge>
      </a>
      <a
        href="#pdlc-incidents"
        className="group space-y-1 rounded-lg px-1.5 py-0.5 -mx-1.5 -my-0.5 hover:bg-accent/50 transition-colors"
      >
        <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground group-hover:text-foreground">
          Incidents
        </p>
        <StatusBadge status={incidentCount > 0 ? 'warning' : 'neutral'}>
          {incidentCount === 1 ? '1 incident' : `${incidentCount} incidents`}
        </StatusBadge>
      </a>
    </section>
  )
}
