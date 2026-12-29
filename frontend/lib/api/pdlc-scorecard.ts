/**
 * PRD-325 Wave 2 — Typed API client for Verification Scorecards and SEC-08 test integrity
 * (`/api/v1/pdlc/changes/{run_id}/scorecard`). All calls flow through `apiClient`.
 */
import { apiClient } from '@/lib/api-client'
import type { PdlcRiskTier } from './pdlc'

export type PdlcRoutingDecision =
  | 'auto_eligible'
  | 'single_approver'
  | 'segregated_four_eyes'

export type PdlcTestIntegrityVerdict = 'ALLOW' | 'ESCALATE' | 'ERROR'

export interface PdlcTestIntegrityFinding {
  readonly code: string
  readonly severity: string
  readonly path?: string | null
  readonly detail?: string | null
}

export interface PdlcAcCoverage {
  readonly expected: readonly string[]
  readonly verified: readonly string[]
  readonly failed: readonly string[]
  readonly missing: readonly string[]
  readonly coverage_ratio: number | null
  readonly complete: boolean
  readonly warnings: readonly string[]
}

export interface PdlcTestIntegrity {
  readonly verdict: PdlcTestIntegrityVerdict
  readonly passed: boolean
  readonly escalates_to_sensitive: boolean
  readonly base_check_cmd: string | null
  readonly base_config_sha256: string | null
  readonly pr_attempted_harness_override: boolean
  readonly finding_codes: readonly string[]
  readonly findings: readonly PdlcTestIntegrityFinding[]
  readonly elapsed_ms: number | null
}

export interface PdlcReviewAttestation {
  readonly present: boolean
  readonly event_id: string | null
  readonly attestation_sha256: string | null
  readonly verdict_kind: string | null
  readonly blocking: boolean
  readonly digest_valid: boolean | null
  readonly signature_status: string | null
  readonly verified: boolean
  readonly commit_matches: boolean | null
  readonly telemetry_present: boolean
}

export interface PdlcScorecardSpeed {
  readonly complete: boolean
  readonly intake_to_check_seconds: number | null
  readonly intake_to_review_attestation_seconds: number | null
  readonly total_run_wall_seconds: number | null
  readonly gaps: readonly string[]
}

export interface PdlcScorecardCost {
  readonly complete: boolean
  readonly partial_cost_usd: number | null
  readonly run_llm_cost_usd: number | null
  readonly review_llm_cost_usd: number | null
  readonly sandbox_seconds: number | null
  readonly sandbox_cost_usd: number | null
  readonly sandbox_rate_usd_per_hour: number | null
  readonly gaps: readonly string[]
}

export interface PdlcVerificationScorecard {
  readonly run_id: string
  readonly repo: string | null
  readonly pull: number | null
  readonly base_sha: string | null
  readonly head_sha: string | null
  readonly check_outcome: string | null
  readonly ac_coverage: PdlcAcCoverage
  readonly test_integrity: PdlcTestIntegrity
  readonly review_attestation: PdlcReviewAttestation
  readonly speed_to_verified_good_seconds: number | null
  readonly cost_per_verified_task_usd: number | null
  readonly speed: PdlcScorecardSpeed
  readonly cost: PdlcScorecardCost
  readonly base_risk_tier: PdlcRiskTier | string | null
  readonly final_risk_tier: PdlcRiskTier | string | null
  readonly escalation_reasons: readonly string[]
  readonly is_verified_good: boolean
  readonly merge_blocked: boolean
  readonly block_reasons: readonly string[]
  readonly routing_decision: PdlcRoutingDecision
  readonly standing_rule_opted_in: boolean
  readonly standing_rule_name: string | null
  readonly telemetry_gaps: readonly string[]
}

export function getVerificationScorecard(runId: string): Promise<PdlcVerificationScorecard> {
  return apiClient.get<PdlcVerificationScorecard>(
    `/api/v1/pdlc/changes/${encodeURIComponent(runId)}/scorecard`,
  )
}
