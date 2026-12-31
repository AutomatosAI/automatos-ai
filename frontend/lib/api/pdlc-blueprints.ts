/**
 * PRD-326 Wave 2A (US-202, US-203) — Typed API client for PDLC Automation Blueprints
 * (`/api/v1/pdlc/blueprints*`). All HTTP calls flow through `apiClient`.
 */
import { apiClient } from '@/lib/api-client'
import type { AppRollout, BuildCodes, BuildToApprove } from '@/types/pdlc-build'

export type BlueprintWebhookProfile = 'ddef_hmac' | 'shopify_hmac' | 'standard_webhooks'
export type BlueprintSecretDeliveryMode = 'external_secrets' | 'sealed_secrets' | 'cluster_agent'

export interface BlueprintApprovalCardPayload {
  readonly schema_version: 'blueprint_approval@1'
  readonly blueprint_id: string
  readonly app_id: string
  readonly app_name: string
  readonly trigger_event: string
  readonly webhook_profile: string
  readonly connector_action: string
  readonly required_scope_tier: string
  readonly connection_ready: boolean
  readonly llm_tokens_at_runtime: number
  readonly redact_fields: readonly string[]
  readonly stg_verified: boolean
  readonly prod_namespace: string
  readonly prod_replicas: number
  readonly source_run_id?: string | null
  readonly image_digest?: string | null
  readonly scorecard_verified?: boolean
  readonly status: string
  readonly approval_grant_id?: number | null
  readonly connect_app_needed?: boolean
  /** Null once it is approved, and on a card saved before builds were offered. */
  readonly build?: BuildToApprove | null
  /** The build that was approved, once the automation is on. */
  readonly approved_build?: BuildCodes | null
  /** The pull request that its approval opened, once the automation is on. */
  readonly pull_request?: string | null
  readonly app_rollout?: AppRollout | null
  readonly app_rollout_says?: string | null
  readonly needs_another_person?: boolean
  /** What the person who asked may do. A card in a chat does not have it: it is saved for everybody who reads the chat. */
  readonly viewer?: { readonly may_approve: boolean; readonly reason: string | null }
}

export interface PdlcBlueprintRecord {
  readonly id: string
  readonly workspace_id?: string
  readonly app_id: string
  readonly app_name?: string | null
  readonly spec_deliverable_id?: string | null
  readonly source_run_id?: string | null
  readonly trigger_event: string
  readonly webhook_profile: string
  readonly connector_action?: string | null
  readonly allowlist?: readonly string[]
  readonly allowlist_count?: number
  readonly allowlist_sha256?: string | null
  readonly redact_fields?: readonly string[]
  readonly secret_delivery_mode?: string | null
  readonly blueprint_yaml?: string | null
  readonly companion_workflow_ids?: Readonly<Record<string, string>>
  readonly secret_metadata?: Readonly<Record<string, unknown>>
  readonly prod_approval_grant_id?: number | null
  readonly digest_sha256?: string | null
  readonly status: string
  readonly created_by?: number | null
  readonly created_at?: string | null
  readonly updated_at?: string | null
  readonly approval_card?: BlueprintApprovalCardPayload | null
}

export interface ComposeBlueprintRequest {
  readonly app_id: string
  readonly spec_deliverable_id: string
  readonly source_run_id?: string
  readonly trigger_event: string
  readonly webhook_profile?: BlueprintWebhookProfile | string
  readonly connector_action: string
  readonly allowlist?: readonly string[]
  readonly redact_fields?: readonly string[]
  readonly secret_delivery_mode?: BlueprintSecretDeliveryMode | string
}

export interface ComposeBlueprintResponse {
  readonly blueprint: PdlcBlueprintRecord
  readonly connect_app_card?: Readonly<Record<string, unknown>> | null
  readonly approval_card?: BlueprintApprovalCardPayload | null
}

export interface ListBlueprintsResponse {
  readonly blueprints: readonly PdlcBlueprintRecord[]
  /** Whether the person who asked may approve automations here at all, and in words why not. */
  readonly viewer?: { readonly may_approve: boolean; readonly reason: string | null }
}

export interface GetBlueprintResponse {
  readonly blueprint: PdlcBlueprintRecord
  readonly approval_card: BlueprintApprovalCardPayload
}

export interface StageBlueprintRequest {
  readonly confirmed: true
  readonly confirmed_connector_action: string
  readonly confirmed_allowlist: readonly string[]
  readonly confirmed_redact_fields: readonly string[]
  readonly confirmed_webhook_profile: string
}

export interface StageBlueprintResponse {
  readonly blueprint: PdlcBlueprintRecord
  readonly stg_workflow_id: string
  readonly approval_card: BlueprintApprovalCardPayload
}

export interface ApproveProdBlueprintRequest {
  readonly image_digest: string
  readonly commit_sha: string
  readonly source_run_id: string
  readonly release_id?: string
  readonly approval_grant_id?: number
  readonly confirm_approve?: boolean
}

export interface ApproveProdBlueprintResponse {
  readonly blueprint: PdlcBlueprintRecord
  readonly prod_workflow_id: string
  readonly approval_grant_id: number
  /** True when the automation was on already: its approval was renewed, and nothing was deployed. */
  readonly renewed: boolean
  readonly promotion: Readonly<Record<string, unknown>> | null
  readonly secret_fingerprint_sha256: string
  readonly approval_card: BlueprintApprovalCardPayload
}

export async function composePdlcBlueprint(
  body: ComposeBlueprintRequest,
): Promise<ComposeBlueprintResponse> {
  return apiClient.post<ComposeBlueprintResponse>('/api/v1/pdlc/blueprints/compose', body)
}

export async function listPdlcBlueprints(appId?: string): Promise<ListBlueprintsResponse> {
  const query = appId ? `?app_id=${encodeURIComponent(appId)}` : ''
  return apiClient.get<ListBlueprintsResponse>(`/api/v1/pdlc/blueprints${query}`)
}

export async function getPdlcBlueprint(blueprintId: string): Promise<GetBlueprintResponse> {
  return apiClient.get<GetBlueprintResponse>(
    `/api/v1/pdlc/blueprints/${encodeURIComponent(blueprintId)}`,
  )
}

export async function stagePdlcBlueprint(
  blueprintId: string,
  body: StageBlueprintRequest,
): Promise<StageBlueprintResponse> {
  return apiClient.post<StageBlueprintResponse>(
    `/api/v1/pdlc/blueprints/${encodeURIComponent(blueprintId)}/stage`,
    body,
  )
}

export async function approveProdPdlcBlueprint(
  blueprintId: string,
  body: ApproveProdBlueprintRequest,
): Promise<ApproveProdBlueprintResponse> {
  return apiClient.post<ApproveProdBlueprintResponse>(
    `/api/v1/pdlc/blueprints/${encodeURIComponent(blueprintId)}/approve-prod`,
    body,
  )
}
