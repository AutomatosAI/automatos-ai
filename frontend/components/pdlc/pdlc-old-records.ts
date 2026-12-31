import type { PdlcChangeProof, PdlcReleaseRecord, PdlcRoundsInfo } from '@/lib/api/pdlc'
import type { PdlcVerificationScorecard } from '@/lib/api/pdlc-scorecard'

/**
 * Parts of a change's record are kept as they were written, so one from an older server lacks fields that newer ones
 * have. The types say what the server writes now. Here what is missing becomes "nothing recorded", in one place, and
 * the cards can go by the types: one missing field must not take the page down.
 */
const NO_RISK: PdlcChangeProof['risk'] = { state: null, tier: null, is_sensitive: null, reasons: [], changed_tests: [], error: null }
const NO_CHECK: PdlcChangeProof['check'] = {
  state: null, outcome: null, passed: null, counted: null, commit: null, tests_run: null, failed_count: null,
  failed_tests: [], main_failed_tests: [], new_failed_tests: [], log: '', why: null, error: null,
}
const NO_POLICY: PdlcChangeProof['policy'] = {
  policy: null, asker_may_approve_standard: null, asker_may_approve_sensitive: null, sensitive_approvals_needed: null,
}
const NO_APPROVALS: PdlcChangeProof['approvals'] = { completed: [], pending: [], unlinked_authors: [] }
const NO_GITHUB_CHECK: PdlcChangeProof['github_check'] = {
  posted: false, state: null, name: null, check_run_id: null, commit: null, branch: null, conclusion: null, html_url: '', why: null, error: null,
}
const NO_COVERAGE: PdlcVerificationScorecard['ac_coverage'] = {
  expected: [], verified: [], failed: [], missing: [], coverage_ratio: null, complete: false, warnings: [],
}
/** Nothing recorded about the tests is never "passed". */
const NO_INTEGRITY: PdlcVerificationScorecard['test_integrity'] = {
  verdict: 'ERROR', passed: false, escalates_to_sensitive: false, base_check_cmd: null, base_config_sha256: null,
  pr_attempted_harness_override: false, finding_codes: [], findings: [], elapsed_ms: null,
}
const NO_ATTESTATION: PdlcVerificationScorecard['review_attestation'] = {
  present: false, event_id: null, attestation_sha256: null, verdict_kind: null, blocking: false, digest_valid: null,
  signature_status: null, verified: false, commit_matches: null, telemetry_present: false,
}

/** `value`, with what it lacks (or has as null where a list belongs) taken from `nothing`. */
function filled<T extends object>(value: T | null | undefined, nothing: T): T {
  const known = Object.entries(value ?? {}).filter(([, one]) => one !== undefined && one !== null)
  return { ...nothing, ...Object.fromEntries(known) }
}

function filledScorecard(card: PdlcVerificationScorecard): PdlcVerificationScorecard {
  return {
    ...card,
    ac_coverage: filled(card.ac_coverage, NO_COVERAGE),
    test_integrity: filled(card.test_integrity, NO_INTEGRITY),
    review_attestation: filled(card.review_attestation, NO_ATTESTATION),
    escalation_reasons: card.escalation_reasons ?? [],
    block_reasons: card.block_reasons ?? [],
    telemetry_gaps: card.telemetry_gaps ?? [],
  }
}

function filledRounds(rounds: PdlcRoundsInfo): PdlcRoundsInfo {
  return { ...rounds, check_rounds: rounds.check_rounds ?? [], review_rounds: rounds.review_rounds ?? [] }
}

function filledRelease(release: PdlcReleaseRecord): PdlcReleaseRecord {
  return {
    ...release,
    image_digest: release.image_digest ?? '',
    commit_sha: release.commit_sha ?? '',
    provenance_summary: release.provenance_summary ?? {},
    signed_by: release.signed_by ?? [],
    incidents: release.incidents ?? [],
  }
}

/** A change as the cards may read it, whatever its record lacks. */
export function filledProof(proof: PdlcChangeProof): PdlcChangeProof {
  const approvals = filled(proof.approvals, NO_APPROVALS)
  return {
    ...proof,
    risk: filled(proof.risk, NO_RISK),
    check: filled(proof.check, NO_CHECK),
    policy: filled(proof.policy, NO_POLICY),
    approvals: { ...approvals, pending: approvals.pending.map((card) => ({ ...card, unlinked_authors: card.unlinked_authors ?? [] })) },
    github_check: filled(proof.github_check, NO_GITHUB_CHECK),
    audit_trail: proof.audit_trail ?? [],
    rounds: proof.rounds && filledRounds(proof.rounds),
    releases: proof.releases?.map(filledRelease),
    scorecard: proof.scorecard && filledScorecard(proof.scorecard),
  }
}
