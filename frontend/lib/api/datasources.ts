/**
 * PRD-308 / PRD-309 Wave 2 — Typed API client for workspace Telemetry Datasources
 * (`/api/dashboards/datasources/*`).
 */
import { apiClient } from '@/lib/api-client'
import type { CredentialSourceKind } from '@/lib/api/credentials'

export type TelemetryEngine = 'prometheus' | 'loki'
export type TelemetryAuthMode =
  | 'none'
  | 'bearer'
  | 'basic'
  | 'header'
  | 'proxy_token'
  | 'cluster_proxy'

export interface TelemetryDatasource {
  readonly id: string
  readonly workspace_id: string
  readonly name: string
  readonly engine: TelemetryEngine
  readonly base_url: string
  readonly auth_mode: TelemetryAuthMode
  readonly credential_id: number | null
  readonly credential_name: string | null
  readonly credential_source_kind: CredentialSourceKind | null
  readonly has_credential: boolean
  readonly tenant_label: string
  readonly tenant_values: readonly string[]
  readonly min_interval_seconds: number | null
  readonly is_enabled: boolean
  readonly allow_agent_read: boolean
  readonly created_at: string | null
  readonly updated_at: string | null
}

export interface ClusterProxyDefaults {
  readonly available: boolean
  readonly engine: TelemetryEngine
  readonly base_url: string | null
  readonly tenant_label: string | null
  readonly allowed_tenant_values: readonly string[]
}

export interface CreateTelemetryDatasourceRequest {
  readonly name: string
  readonly engine: TelemetryEngine
  readonly base_url: string
  readonly tenant_label: string
  readonly tenant_values: readonly string[]
  readonly auth_mode?: TelemetryAuthMode
  readonly credential_id?: number | null
  readonly min_interval_seconds?: number | null
  readonly is_enabled?: boolean
  readonly allow_agent_read?: boolean
}

export interface UpdateTelemetryDatasourceRequest {
  readonly name?: string
  readonly base_url?: string
  readonly auth_mode?: TelemetryAuthMode
  readonly credential_id?: number | null
  readonly tenant_label?: string
  readonly tenant_values?: readonly string[]
  readonly min_interval_seconds?: number | null
  readonly is_enabled?: boolean
  readonly allow_agent_read?: boolean
}

export interface TelemetryDatasourceTestResult {
  readonly ok: boolean
  readonly engine: string
  readonly metric_count: number
  readonly label_count: number
  readonly values_hidden: boolean
  readonly took_ms: number
  readonly error: string | null
}

export async function listTelemetryDatasources(): Promise<TelemetryDatasource[]> {
  const res = await apiClient.get<{ datasources: TelemetryDatasource[] }>('/api/dashboards/datasources')
  return res?.datasources ?? []
}

export async function getClusterProxyDefaults(): Promise<ClusterProxyDefaults> {
  return apiClient.get<ClusterProxyDefaults>('/api/dashboards/datasources/cluster-defaults')
}

export async function createTelemetryDatasource(
  body: CreateTelemetryDatasourceRequest,
): Promise<TelemetryDatasource> {
  return apiClient.post<TelemetryDatasource>('/api/dashboards/datasources', body)
}

export async function updateTelemetryDatasource(
  datasourceId: string,
  body: UpdateTelemetryDatasourceRequest,
): Promise<TelemetryDatasource> {
  return apiClient.patch<TelemetryDatasource>(`/api/dashboards/datasources/${encodeURIComponent(datasourceId)}`, body)
}

export async function deleteTelemetryDatasource(
  datasourceId: string,
  options?: { force?: boolean },
): Promise<{ deleted: boolean; id: string; affected_feeds: number }> {
  const path = options?.force
    ? `/api/dashboards/datasources/${encodeURIComponent(datasourceId)}?force=true`
    : `/api/dashboards/datasources/${encodeURIComponent(datasourceId)}`
  return apiClient.delete<{ deleted: boolean; id: string; affected_feeds: number }>(path)
}

export async function testTelemetryDatasource(
  datasourceId: string,
): Promise<TelemetryDatasourceTestResult> {
  return apiClient.post<TelemetryDatasourceTestResult>(
    `/api/dashboards/datasources/${encodeURIComponent(datasourceId)}/test`,
    {},
  )
}
