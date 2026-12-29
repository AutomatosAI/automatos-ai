/**
 * PRD-325 Wave 3 — Typed API client for Compound Learnings and Academy Drills
 * (`/api/v1/pdlc/compound/*`). All calls flow through `apiClient`.
 */
import { apiClient } from '@/lib/api-client'

export type PdlcCompoundDecision =
  | 'ACCEPT'
  | 'SUPERSEDE_REQUIRED'
  | 'HOLD_FOR_HUMAN'
  | 'REJECT'

export interface PdlcAcademyDrill {
  readonly schema_version: string
  readonly drill_id: string
  readonly learning_id: string
  readonly commit_sha: string
  readonly regression_test_path: string
  readonly difficulty: string
  readonly prompt_scenario: string
  readonly expected_decision: string
  readonly misconception_tested: string
}

export interface PdlcCompoundLearning {
  readonly id: string
  readonly workspace_id: string
  readonly app_id: string | null
  readonly source_run_id: string | null
  readonly fingerprint: string
  readonly kind: string
  readonly title: string
  readonly statement: string
  readonly target_artifact: string
  readonly provenance: Readonly<Record<string, unknown>> | null
  readonly evidence_summary: string | null
  readonly test_evidence_path: string | null
  readonly confidence: number | null
  readonly severity: string | null
  readonly stage_b1_decision: string | null
  readonly stage_b2_nli: Readonly<Record<string, unknown>> | string | null
  readonly decision: PdlcCompoundDecision
  readonly reason_code: string | null
  readonly explanation: string | null
  readonly conflicting_rule_ids: readonly string[]
  readonly duplicate_of_rule_id: string | null
  readonly stale_paths: readonly string[]
  readonly supersede_approval_grant_id: number | string | null
  readonly status: string
  readonly proposed_pr_url: string | null
  readonly patch_diff_sha256: string | null
  readonly has_academy_drill: boolean
  readonly academy_drill: PdlcAcademyDrill | null
  readonly created_by_user_id: number | null
  readonly created_at: string | null
  readonly updated_at: string | null
}

export interface PdlcCompoundListResponse {
  readonly items: readonly PdlcCompoundLearning[]
  readonly total: number
}

export interface PdlcCompoundListParams {
  status?: string
  decision?: PdlcCompoundDecision | string
  kind?: string
  app_id?: string
  limit?: number
  offset?: number
}

export interface PdlcCompoundExtractRequest {
  app_id?: string
  run_id?: string
  source_type?: string
  emit_academy_drills?: boolean
  allow_capability_specs?: boolean
  require_nli?: boolean
}

export interface PdlcCompoundExtractResponse {
  readonly items: readonly PdlcCompoundLearning[]
  readonly created_count: number
  readonly skipped_duplicates: number
}

export interface PdlcCompoundProposePrRequest {
  target_artifact?: string
  base_branch?: string
  open_draft_pr?: boolean
  apply_to_memory?: boolean
}

export interface PdlcCompoundProposePrResponse extends PdlcCompoundLearning {
  readonly patch_diff: string
  readonly patch_diff_sha256: string
  readonly branch_name: string
  readonly proposed_pr_url: string | null
}

const COMPOUND = '/api/v1/pdlc/compound'

export function listPdlcCompoundLearnings(
  params?: PdlcCompoundListParams,
): Promise<PdlcCompoundListResponse> {
  const qs = new URLSearchParams()
  if (params?.status) qs.set('status', params.status)
  if (params?.decision) qs.set('decision', params.decision)
  if (params?.kind) qs.set('kind', params.kind)
  if (params?.app_id) qs.set('app_id', params.app_id)
  if (params?.limit !== undefined) qs.set('limit', String(params.limit))
  if (params?.offset !== undefined) qs.set('offset', String(params.offset))
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return apiClient.get<PdlcCompoundListResponse>(`${COMPOUND}${suffix}`)
}

export function getPdlcCompoundLearning(learningId: string): Promise<PdlcCompoundLearning> {
  return apiClient.get<PdlcCompoundLearning>(`${COMPOUND}/${encodeURIComponent(learningId)}`)
}

export function getPdlcCompoundDrill(learningId: string): Promise<PdlcAcademyDrill> {
  return apiClient.get<PdlcAcademyDrill>(`${COMPOUND}/${encodeURIComponent(learningId)}/drill`)
}

export function extractPdlcCompoundLearnings(
  body: PdlcCompoundExtractRequest = {},
): Promise<PdlcCompoundExtractResponse> {
  return apiClient.post<PdlcCompoundExtractResponse>(`${COMPOUND}/extract`, body)
}

export function approvePdlcCompoundSupersede(
  learningId: string,
  reason: string,
): Promise<PdlcCompoundLearning> {
  return apiClient.post<PdlcCompoundLearning>(
    `${COMPOUND}/${encodeURIComponent(learningId)}/approve-supersede`,
    { reason },
  )
}

export function proposePdlcCompoundPr(
  learningId: string,
  body: PdlcCompoundProposePrRequest = {},
): Promise<PdlcCompoundProposePrResponse> {
  return apiClient.post<PdlcCompoundProposePrResponse>(
    `${COMPOUND}/${encodeURIComponent(learningId)}/propose-pr`,
    body,
  )
}

export function rejectPdlcCompoundLearning(
  learningId: string,
  reason: string,
): Promise<PdlcCompoundLearning> {
  return apiClient.post<PdlcCompoundLearning>(
    `${COMPOUND}/${encodeURIComponent(learningId)}/reject`,
    { reason },
  )
}
