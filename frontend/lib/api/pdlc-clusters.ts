/**
 * PRD-326 Wave 2B (US-206) — Typed API client for PDLC Outbound Cluster Agents
 * (`/api/v1/pdlc/clusters*`). All HTTP calls flow through `apiClient`.
 */
import { apiClient } from '@/lib/api-client'

export type PdlcClusterAgentStatus =
  | 'pending_registration'
  | 'online'
  | 'degraded'
  | 'offline'
  | 'revoked'
  | (string & {})

export interface PdlcClusterAgentRecord {
  readonly id: string
  readonly name: string
  readonly cluster_slug: string
  readonly allowed_namespaces: readonly string[]
  readonly managed_secret_names: readonly string[]
  readonly sandbox_namespace?: string | null
  readonly key_id: string
  readonly status: PdlcClusterAgentStatus
  readonly agent_version?: string | null
  readonly last_heartbeat_at?: string | null
  readonly capabilities?: readonly string[]
  readonly revoked_at?: string | null
  readonly created_at?: string
}

export interface PdlcClusterJobRecord {
  readonly id: string
  readonly cluster_agent_id: string
  readonly promotion_id?: string | null
  readonly job_type: string
  readonly target_namespace: string
  readonly key_id: string
  readonly status: string
  readonly leased_at?: string | null
  readonly completed_at?: string | null
  readonly result_summary?: Readonly<Record<string, unknown>> | null
  readonly envelope_purged?: boolean
  readonly created_at?: string
}

export interface CreateClusterBootstrapTokenRequest {
  readonly name: string
  readonly cluster_slug: string
  readonly allowed_namespaces: readonly string[]
  readonly managed_secret_names: readonly string[]
  readonly sandbox_namespace?: string | null
  readonly capabilities?: readonly string[]
}

export interface CreateClusterBootstrapTokenResponse {
  readonly cluster: PdlcClusterAgentRecord
  readonly bootstrap_token: string
  readonly expires_at: string
  readonly helm_install_command: string
}

export interface ListPdlcClustersResponse {
  readonly clusters: readonly PdlcClusterAgentRecord[]
}

export interface ListPdlcClusterJobsResponse {
  readonly jobs: readonly PdlcClusterJobRecord[]
}

export interface RotateClusterKeysRequest {
  readonly agent_public_key_ed25519?: string
  readonly secret_encryption_public_key_x25519?: string
}

export interface RotateClusterKeysResponse {
  readonly cluster: PdlcClusterAgentRecord
  readonly key_id: string
  readonly rotation_requested?: boolean
}

export interface RevokeClusterResponse {
  readonly cluster: PdlcClusterAgentRecord
}

export async function createPdlcClusterBootstrapToken(
  body: CreateClusterBootstrapTokenRequest,
): Promise<CreateClusterBootstrapTokenResponse> {
  return apiClient.post<CreateClusterBootstrapTokenResponse>(
    '/api/v1/pdlc/clusters/bootstrap-token',
    body,
  )
}

export async function listPdlcClusters(): Promise<ListPdlcClustersResponse> {
  return apiClient.get<ListPdlcClustersResponse>('/api/v1/pdlc/clusters')
}

export async function listPdlcClusterJobs(clusterId: string): Promise<ListPdlcClusterJobsResponse> {
  return apiClient.get<ListPdlcClusterJobsResponse>(
    `/api/v1/pdlc/clusters/${encodeURIComponent(clusterId)}/jobs`,
  )
}

export async function rotatePdlcClusterKeys(
  clusterId: string,
  body: RotateClusterKeysRequest = {},
): Promise<RotateClusterKeysResponse> {
  return apiClient.post<RotateClusterKeysResponse>(
    `/api/v1/pdlc/clusters/${encodeURIComponent(clusterId)}/rotate-keys`,
    body,
  )
}

export async function revokePdlcCluster(clusterId: string): Promise<RevokeClusterResponse> {
  return apiClient.post<RevokeClusterResponse>(
    `/api/v1/pdlc/clusters/${encodeURIComponent(clusterId)}/revoke`,
    {},
  )
}
