/**
 * PRD-323 Wave 2 — Typed API client for PDLC PR Review Bot (`/api/v1/pdlc/reviews/*`).
 * All calls flow through `apiClient`.
 */
import { apiClient } from '@/lib/api-client'

export type PdlcReviewSeverity = 'nit' | 'minor' | 'major' | 'blocker'
export type PdlcReviewBlockOn = 'none' | 'blocker' | 'major'
export type PdlcReviewForge = 'github' | 'gitlab'

export interface PdlcReviewFinding {
  readonly path: string
  readonly line: number | null
  readonly side: string
  readonly severity: PdlcReviewSeverity | string
  readonly title: string
  readonly body: string
  readonly fingerprint: string
}

export interface PdlcReviewRunSummary {
  readonly run_id: string
  readonly forge?: PdlcReviewForge | string
  readonly state: string
  readonly outcome: string | null
  readonly repo: string | null
  readonly pull: number | null
  readonly commit: string | null
  readonly branch: string | null
  readonly started_at: string | null
  readonly ended_at: string | null
  readonly summary: string
  readonly blocking: boolean
  readonly inline_count: number
  readonly demoted_count: number
  readonly resolved_stale_count: number
  readonly findings_count: number
  readonly review_url: string | null
  readonly check_url: string | null
  readonly event: string
  readonly attestation_event_id?: string | null
  readonly diff_sha256?: string | null
}

export interface PdlcReviewAttestationPayload {
  readonly schema_version: string
  readonly forge: PdlcReviewForge | string
  readonly repo: string
  readonly pull: number
  readonly commit: string
  readonly branch: string
  readonly run_id: string
  readonly diff_sha256: string
  readonly config_digest: string
  readonly attestation_sha256: string
  readonly resolved_stale_count: number
  readonly resolved_thread_ids: readonly string[]
}

export interface PdlcReviewAttestationResponse {
  readonly event_id: string | null
  readonly audit_log_id: number | null
  readonly action: string
  readonly resource_id: string | null
  readonly recorded_at: string | null
  readonly key_id: string | null
  readonly signature_status: string
  readonly signature_present: boolean
  readonly content_digest: string | null
  readonly digest_valid: boolean
  readonly verified: boolean
  readonly attestation: PdlcReviewAttestationPayload
}

export interface PdlcReviewMetrics {
  readonly total_reviews: number
  readonly completed_reviews: number
  readonly blocking_reviews: number
  readonly total_inline_comments: number
  readonly total_demoted_comments: number
  readonly inline_anchor_rate: number | null
  readonly total_resolved_stale: number
}

export interface PdlcReviewRunsResponse {
  readonly runs: readonly PdlcReviewRunSummary[]
  readonly metrics: PdlcReviewMetrics
}

export interface PdlcReviewRunDetail extends PdlcReviewRunSummary {
  readonly findings: readonly PdlcReviewFinding[]
}

export interface PdlcReviewBotConfig {
  enabled: boolean
  triggers: string[]
  lenses: string[]
  min_severity: PdlcReviewSeverity
  block_on: PdlcReviewBlockOn
  ignore_paths: string[]
  max_comments: number
  auto_resolve: boolean
  check_name: string
}

export interface PdlcStartReviewRequest {
  pr_url?: string
  repo?: string
  pull?: number
  forge?: PdlcReviewForge
}

export interface PdlcStartReviewResponse {
  readonly run_id: string
  readonly forge?: PdlcReviewForge | string
  readonly repo: string
  readonly pull: number
  readonly commit: string
  readonly branch: string
  readonly pr_url: string
  readonly state: string
}

export interface PdlcReviewConfigResponse {
  readonly forge?: PdlcReviewForge | string
  readonly repo: string
  readonly source: 'repo' | 'default'
  readonly config: PdlcReviewBotConfig
  readonly yaml: string
}

export interface PdlcValidateReviewConfigResponse {
  readonly valid: boolean
  readonly config: PdlcReviewBotConfig
  readonly yaml: string
}

const REVIEWS = '/api/v1/pdlc/reviews'

export function listPdlcReviewRuns(params?: {
  limit?: number
  repo?: string
}): Promise<PdlcReviewRunsResponse> {
  const qs = new URLSearchParams()
  qs.set('limit', String(params?.limit ?? 25))
  if (params?.repo?.trim()) qs.set('repo', params.repo.trim())
  return apiClient.get<PdlcReviewRunsResponse>(`${REVIEWS}/runs?${qs.toString()}`)
}

export function getPdlcReviewRun(runId: string): Promise<PdlcReviewRunDetail> {
  return apiClient.get<PdlcReviewRunDetail>(`${REVIEWS}/runs/${encodeURIComponent(runId)}`)
}

export function getPdlcReviewAttestation(runId: string): Promise<PdlcReviewAttestationResponse> {
  return apiClient.get<PdlcReviewAttestationResponse>(
    `${REVIEWS}/runs/${encodeURIComponent(runId)}/attestation`,
  )
}

export function startPdlcReview(body: PdlcStartReviewRequest): Promise<PdlcStartReviewResponse> {
  return apiClient.post<PdlcStartReviewResponse>(`${REVIEWS}/start`, body)
}

export function getPdlcReviewConfig(
  repo: string,
  forge?: PdlcReviewForge,
): Promise<PdlcReviewConfigResponse> {
  const qs = new URLSearchParams({ repo: repo.trim() })
  if (forge && forge !== 'github') qs.set('forge', forge)
  return apiClient.get<PdlcReviewConfigResponse>(`${REVIEWS}/config?${qs.toString()}`)
}

export function validatePdlcReviewConfig(body: {
  yaml?: string
  config?: PdlcReviewBotConfig
}): Promise<PdlcValidateReviewConfigResponse> {
  return apiClient.post<PdlcValidateReviewConfigResponse>(`${REVIEWS}/validate-config`, body)
}
