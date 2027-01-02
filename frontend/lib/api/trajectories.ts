/**
 * PRD-328 Wave 3 (US-304) — Typed API client for ATIF v2.0 Trajectories,
 * cross-runtime DuckDB analytics, multi-CLI import, and HARNESS learning extraction.
 */
import { apiClient } from '@/lib/api-client'

export type TrajectoryImportFormat =
  | 'auto'
  | 'atif'
  | 'claude-code'
  | 'antigravity-cli'
  | 'codex'
  | 'cursor-cli'
  | 'otel'

export interface InterruptedActionChip {
  readonly action_id?: string
  readonly id?: string
  readonly name?: string
  readonly action_name?: string
  readonly kind?: string
}

export interface TrajectorySummary {
  readonly id: string
  readonly workspace_id: string
  readonly source_kind: string
  readonly source_id: string | null
  readonly source_runtime: string
  readonly status: string
  readonly title: string
  readonly otel_trace_id: string | null
  readonly trajectory_sha256: string
  readonly step_count: number
  readonly action_count: number
  readonly failed_action_count: number
  readonly canonical_action_count: number
  readonly input_tokens: number
  readonly output_tokens: number
  readonly estimated_cost_usd: number
  readonly interrupted_actions: readonly InterruptedActionChip[]
  readonly pii_redacted: boolean
  readonly created_at: string | null
  readonly expires_at: string | null
}

export interface TrajectoryListResponse {
  readonly items: readonly TrajectorySummary[]
  readonly count: number
}

export interface RuntimeAnalyticsRow {
  readonly source_runtime: string
  readonly trajectory_count: number
  readonly completed_count: number
  readonly interrupted_count: number
  readonly failed_count: number
  readonly total_actions: number
  readonly failed_actions: number
  readonly failure_rate: number
  readonly input_tokens: number
  readonly output_tokens: number
  readonly estimated_cost_usd: number
}

export interface CanonicalActionAnalyticsRow {
  readonly kind: string
  readonly total_calls: number
  readonly failed_calls: number
  readonly failure_rate: number
}

export interface CrashedHotspotRow {
  readonly source_runtime: string
  readonly action_name: string
  readonly occurrences: number
}

export interface TrajectoryAnalyticsResponse {
  readonly engine: 'duckdb' | 'python_fallback'
  readonly summary: {
    readonly total_trajectories: number
    readonly scanned_files: number
    readonly scanned_bytes: number
    readonly truncated: boolean
    readonly total_actions: number
    readonly failed_actions: number
    readonly overall_failure_rate: number
    readonly interrupted_trajectories: number
  }
  readonly by_runtime: readonly RuntimeAnalyticsRow[]
  readonly by_canonical_action: readonly CanonicalActionAnalyticsRow[]
  readonly crashed_hotspots: readonly CrashedHotspotRow[]
  readonly token_cost_rollup: {
    readonly total_input_tokens: number
    readonly total_output_tokens: number
    readonly total_cost_usd: number
    readonly parent_trajectories: number
    readonly subagent_trajectories: number
  }
}

export interface ExtractedLearningProposal {
  readonly fingerprint: string
  readonly kind: string
  readonly title: string
  readonly statement: string
  readonly target_artifact: string
  readonly decision: string
  readonly reason_code: string
  readonly explanation: string
  readonly learning_id: string | null
}

export interface ExtractLearningsResponse {
  readonly trajectory_id: string
  readonly proposals: readonly ExtractedLearningProposal[]
  readonly persisted_learning_ids: readonly string[]
}

export async function listTrajectories(params?: {
  source_runtime?: string
  status?: string
  limit?: number
}): Promise<TrajectoryListResponse> {
  const qs = new URLSearchParams()
  if (params?.source_runtime) qs.set('source_runtime', params.source_runtime)
  if (params?.status) qs.set('status', params.status)
  if (params?.limit) qs.set('limit', String(params.limit))
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return apiClient.get<TrajectoryListResponse>(`/api/v1/trajectories${suffix}`)
}

export async function getTrajectoryAnalytics(params?: {
  source_runtime?: string
  days?: number
}): Promise<TrajectoryAnalyticsResponse> {
  const qs = new URLSearchParams()
  if (params?.source_runtime) qs.set('source_runtime', params.source_runtime)
  if (params?.days) qs.set('days', String(params.days))
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return apiClient.get<TrajectoryAnalyticsResponse>(`/api/v1/trajectories/analytics${suffix}`)
}

export async function importTrajectoryPayload(
  rawText: string,
  options?: { format?: TrajectoryImportFormat; title?: string },
): Promise<TrajectorySummary> {
  const qs = new URLSearchParams()
  if (options?.format && options.format !== 'auto') qs.set('format', options.format)
  if (options?.title?.trim()) qs.set('title', options.title.trim())
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  const headers = await apiClient.getAuthHeaders()
  const base = apiClient.getBaseUrl()
  const response = await fetch(`${base}/api/v1/trajectories/import${suffix}`, {
    method: 'POST',
    credentials: 'include',
    headers: {
      ...headers,
      'Content-Type': 'application/x-ndjson',
    },
    body: rawText,
  })
  if (!response.ok) {
    let detail = `Import failed (${response.status})`
    try {
      const body = (await response.json()) as { detail?: string }
      if (typeof body?.detail === 'string' && body.detail) detail = body.detail
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  return (await response.json()) as TrajectorySummary
}

export async function extractTrajectoryLearnings(
  trajectoryId: string,
): Promise<ExtractLearningsResponse> {
  return apiClient.post<ExtractLearningsResponse>(
    `/api/v1/trajectories/${encodeURIComponent(trajectoryId)}/extract-learnings`,
    {},
  )
}

export async function deleteTrajectory(trajectoryId: string): Promise<void> {
  await apiClient.delete(`/api/v1/trajectories/${encodeURIComponent(trajectoryId)}`)
}

export async function downloadAtifFromEndpoint(endpoint: string, filename: string): Promise<void> {
  const headers = await apiClient.getAuthHeaders()
  const base = apiClient.getBaseUrl()
  const response = await fetch(`${base}${endpoint}`, {
    method: 'GET',
    credentials: 'include',
    headers,
  })
  if (!response.ok) {
    throw new Error(`Export failed (${response.status})`)
  }
  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  try {
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
  } finally {
    URL.revokeObjectURL(url)
  }
}

export function downloadMissionTrajectory(missionId: string): Promise<void> {
  return downloadAtifFromEndpoint(
    `/api/missions/${encodeURIComponent(missionId)}/trajectory.atif.jsonl`,
    `mission-${missionId}.atif.jsonl`,
  )
}

export function downloadPdlcChangeTrajectory(runId: string): Promise<void> {
  return downloadAtifFromEndpoint(
    `/api/v1/pdlc/changes/${encodeURIComponent(runId)}/trajectory.atif.jsonl`,
    `pdlc-change-${runId}.atif.jsonl`,
  )
}

export function downloadPersistedTrajectory(trajectoryId: string): Promise<void> {
  return downloadAtifFromEndpoint(
    `/api/v1/trajectories/${encodeURIComponent(trajectoryId)}/download`,
    `trajectory-${trajectoryId}.atif.jsonl`,
  )
}
