/**
 * PRD-327 Wave 1 (US-104) — Typed API client for Unified PDLC Deploy Targets
 * (`/api/v1/pdlc/deploy-targets*`). All HTTP calls flow through `apiClient`.
 */
import { apiClient } from '@/lib/api-client'

export type DeployTargetKind = 'cloud_hosting' | 'cluster_agent' | (string & {})

export type DeployTargetStatus =
  | 'active'
  | 'online'
  | 'pending'
  | 'pending_registration'
  | 'degraded'
  | 'offline'
  | 'revoked'
  | 'error'
  | (string & {})

export interface PdlcDeployTargetRecord {
  readonly id: string
  readonly provider: string
  readonly kind: DeployTargetKind
  readonly name: string
  readonly status: DeployTargetStatus
  readonly region_or_location?: string | null
  readonly url_or_endpoint?: string | null
  readonly capabilities: readonly string[]
  readonly metadata?: Readonly<Record<string, unknown>> | null
  readonly created_at?: string | null
  readonly updated_at?: string | null
}

export interface PdlcDeployTargetProviderRecord {
  readonly provider_id: string
  readonly display_name: string
  readonly kind: DeployTargetKind
  readonly supports_static_bundle?: boolean
  readonly connect_href?: string | null
}

export interface ListPdlcDeployTargetsResponse {
  readonly targets: readonly PdlcDeployTargetRecord[]
  readonly providers: readonly PdlcDeployTargetProviderRecord[]
}

export interface ProbePdlcDeployTargetResponse {
  readonly target_id: string
  readonly provider: string
  readonly kind: DeployTargetKind
  readonly ok: boolean
  readonly status: string
  readonly message: string
  readonly details?: Readonly<Record<string, unknown>> | null
}

export interface ListPdlcDeployTargetsParams {
  readonly provider?: string
  readonly kind?: string
}

export async function listPdlcDeployTargets(
  params?: ListPdlcDeployTargetsParams,
): Promise<ListPdlcDeployTargetsResponse> {
  const qs = new URLSearchParams()
  if (params?.provider) qs.set('provider', params.provider)
  if (params?.kind) qs.set('kind', params.kind)
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return apiClient.get<ListPdlcDeployTargetsResponse>(`/api/v1/pdlc/deploy-targets${suffix}`)
}

export async function probePdlcDeployTarget(
  targetId: string,
): Promise<ProbePdlcDeployTargetResponse> {
  return apiClient.post<ProbePdlcDeployTargetResponse>(
    `/api/v1/pdlc/deploy-targets/${encodeURIComponent(targetId)}/probe`,
    {},
  )
}
