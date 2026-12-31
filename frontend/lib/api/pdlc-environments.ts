/**
 * PRD-326 Wave 1 (US-104) — Typed API client for PDLC environments, promotions,
 * GitOps preview, and unified Change Timeline (`/api/v1/pdlc/*`).
 * All HTTP calls flow through `apiClient`.
 */
import { apiClient } from '@/lib/api-client'
import type { AppRollout, BuildToApprove } from '@/types/pdlc-build'

export type PdlcGuardrailMode = 'sandbox' | 'allowlist' | 'live'
export type PdlcDeployBridgeMode = 'gitops_pr' | 'cluster_agent' | 'custom_executor'
export type PdlcEnvPreset = 'three_stage_k8s' | 'single_stage' | 'custom'
export type PdlcPromotionStatus =
  | 'pending'
  | 'awaiting_approval'
  | 'pr_opened'
  | 'deploying'
  | 'verifying'
  | 'live'
  | 'failed'
  | 'rolled_back'

/** Where the approval of one environment's build stands. */
export type PdlcPromotionApprovalState =
  | 'none'
  | 'pending'
  | 'granted'
  | 'expired'
  | 'used'
  /** By who asked for it or worked on the change, where the workspace wants a second person. */
  | 'given_by_an_asker'
  | 'not_shown'

export interface PdlcPromotionApproval {
  readonly needed: boolean
  readonly state: PdlcPromotionApprovalState
  readonly approval_grant_id?: number | null
  readonly expires_at?: string | null
  /** The workspace wants a yes from somebody who did not ask for it or work on the change. */
  readonly needs_another_person?: boolean
}

export interface PdlcPromotionOffer {
  readonly build: BuildToApprove
  readonly approval: PdlcPromotionApproval
  readonly rollout: AppRollout
  readonly rollout_says: string
  /** What the person who asked may do, and in words why they may not promote. */
  readonly viewer: { readonly may_ask: boolean; readonly may_promote: boolean; readonly reason: string | null }
}

export interface PdlcAppEnvironment {
  readonly id?: string
  readonly app_id?: string
  readonly env_name: string
  readonly stage_order: number
  readonly namespace: string
  readonly guardrail_mode: PdlcGuardrailMode
  readonly require_human_approval: boolean
  readonly replicas: number
  readonly deploy_bridge_mode: PdlcDeployBridgeMode
  readonly bridge_config?: Readonly<Record<string, unknown>>
  readonly network_policy_egress_hosts?: readonly string[]
  readonly resource_quota?: Readonly<Record<string, unknown>>
  readonly last_deployed_digest?: string | null
  readonly last_release_id?: string | null
  readonly status?: string
  readonly promotion_offer?: PdlcPromotionOffer
  readonly created_at?: string | null
  readonly updated_at?: string | null
}

export interface PdlcAppEnvironmentsResponse {
  readonly app_id: string
  readonly env_preset: PdlcEnvPreset | string
  readonly deploy_bridge_mode: PdlcDeployBridgeMode | string
  readonly environments: readonly PdlcAppEnvironment[]
}

export interface PdlcEnvironmentPromotion {
  readonly id: string
  readonly app_id: string
  readonly environment_id: string
  readonly env_name?: string | null
  readonly source_run_id?: string | null
  readonly release_id?: string | null
  readonly blueprint_id?: string | null
  readonly image_digest: string
  readonly commit_sha: string
  readonly approval_grant_id?: number | null
  readonly gitops_pr_url?: string | null
  readonly gitops_pr_number?: number | null
  readonly cluster_job_id?: string | null
  readonly status: PdlcPromotionStatus | string
  readonly health_summary?: Readonly<Record<string, unknown>> | null
  readonly promoted_by?: number | null
  readonly created_at?: string | null
  readonly updated_at?: string | null
}

export interface PdlcPromotionsResponse {
  readonly promotions: readonly PdlcEnvironmentPromotion[]
}

export interface PdlcPromoteRequest {
  readonly image_digest: string
  readonly commit_sha: string
  readonly source_run_id?: string
  readonly release_id?: string
  readonly blueprint_id?: string
  readonly approval_grant_id?: number
  /** Ask for the approval instead of promoting. */
  readonly request_approval?: true
}

/** The answer to `request_approval`: nothing was promoted. */
export interface PdlcApprovalAsked {
  readonly status: 'awaiting_approval'
  readonly approval_grant_id: number
  readonly promotion: null
}

export interface PdlcGitOpsPreviewRequest {
  readonly env_name: string
  readonly image_digest: string
  readonly commit_sha?: string
}

export interface PdlcGitOpsPreviewResponse {
  readonly files: Readonly<Record<string, string>>
  readonly secret_mode: string
  readonly warnings: readonly string[]
}

export type ChangeTimelineStageStatus =
  | 'completed'
  | 'in_progress'
  | 'action_required'
  | 'pending'
  | 'failed'
  | 'rolled_back'

export interface ChangeTimelineStageItem {
  readonly id: string
  readonly title: string
  readonly kind?: string
  readonly status?: string
  readonly href?: string | null
}

export interface ChangeTimelineStage {
  readonly key: string
  readonly label: string
  readonly status: ChangeTimelineStageStatus
  readonly ref?: string | null
  readonly href?: string | null
  readonly environment?: string | null
  readonly approval_grant_id?: number | null
  readonly blueprint_id?: string | null
  readonly count?: number | null
  readonly items?: readonly ChangeTimelineStageItem[]
}

export interface ChangeTimelineDeployBridge {
  readonly mode?: string | null
  readonly gitops_pr_url?: string | null
  readonly cluster_agent_id?: string | null
}

export interface ChangeTimelinePayload {
  readonly schema_version: 'change_timeline@1'
  readonly run_id: string
  readonly app_id: string | null
  readonly app_name: string | null
  readonly title: string
  readonly overall_status: string
  readonly plain_english_summary: string
  readonly stages: readonly ChangeTimelineStage[]
  readonly deploy_bridge?: ChangeTimelineDeployBridge | null
  readonly updated_at: string
}

export async function getPdlcAppEnvironments(appId: string): Promise<PdlcAppEnvironmentsResponse> {
  return apiClient.get<PdlcAppEnvironmentsResponse>(
    `/api/v1/pdlc/apps/${encodeURIComponent(appId)}/environments`,
  )
}

export async function updatePdlcAppEnvironments(
  appId: string,
  environments: readonly PdlcAppEnvironment[],
): Promise<PdlcAppEnvironmentsResponse> {
  return apiClient.put<PdlcAppEnvironmentsResponse>(
    `/api/v1/pdlc/apps/${encodeURIComponent(appId)}/environments`,
    { environments },
  )
}

export async function applyPdlcEnvPreset(
  appId: string,
  preset: 'three_stage_k8s' | 'single_stage' = 'three_stage_k8s',
): Promise<PdlcAppEnvironmentsResponse> {
  return apiClient.post<PdlcAppEnvironmentsResponse>(
    `/api/v1/pdlc/apps/${encodeURIComponent(appId)}/environments/apply-preset`,
    { preset },
  )
}

export async function promotePdlcEnvironment(
  appId: string,
  envName: string,
  body: PdlcPromoteRequest,
): Promise<PdlcEnvironmentPromotion | PdlcApprovalAsked> {
  return apiClient.post<PdlcEnvironmentPromotion | PdlcApprovalAsked>(
    `/api/v1/pdlc/apps/${encodeURIComponent(appId)}/environments/${encodeURIComponent(envName)}/promote`,
    body,
  )
}

export async function listPdlcAppPromotions(appId: string): Promise<PdlcPromotionsResponse> {
  return apiClient.get<PdlcPromotionsResponse>(
    `/api/v1/pdlc/apps/${encodeURIComponent(appId)}/promotions`,
  )
}

export async function previewPdlcGitOps(
  appId: string,
  body: PdlcGitOpsPreviewRequest,
): Promise<PdlcGitOpsPreviewResponse> {
  return apiClient.post<PdlcGitOpsPreviewResponse>(
    `/api/v1/pdlc/apps/${encodeURIComponent(appId)}/gitops/preview`,
    body,
  )
}

export async function getPdlcChangeTimeline(runId: string): Promise<ChangeTimelinePayload> {
  return apiClient.get<ChangeTimelinePayload>(
    `/api/v1/pdlc/changes/${encodeURIComponent(runId)}/timeline`,
  )
}
