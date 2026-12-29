/**
 * PRD-321 Wave 1C — Typed API client for PDLC apps, approval policy, GitHub link,
 * and Change Proof runs (`/api/v1/pdlc/*`). All calls flow through `apiClient`.
 */
import { apiClient } from '@/lib/api-client'

export type PdlcAppLevel = 'connected' | 'checkable' | 'traceable' | 'releasable'
export type PdlcApprovalPolicyValue = 'separate' | 'separate_when_sensitive' | 'flexible'
export type PdlcRiskTier = 'routine' | 'standard' | 'sensitive'
export type PdlcWorkflowKind = 'prove_pr' | 'ticket_to_merge' | 'release_build'
export type PdlcProvenanceMode = 'github_attestations' | 'cosign_key' | 'both'
export type PdlcAlertRulesOutcome = 'passed' | 'skipped' | 'failed' | 'could not check'
export type PdlcReleaseStatus =
  | 'pending'
  | 'verifying'
  | 'awaiting_approval'
  | 'releasing'
  | 'watching'
  | 'released'
  | 'rolled_back'
  | 'failed'
export type PdlcIncidentLinkKind = 'auto' | 'manual'
export type PdlcCheckOutcome =
  | 'passed'
  | 'passed (uncounted)'
  | 'failed'
  | 'no tests found'
  | 'could not check'
export type PdlcBuildOutcome = 'built' | 'skipped' | 'failed' | 'could not build'

export interface PdlcMainBaseline {
  readonly commit: string
  readonly outcome: PdlcCheckOutcome
  readonly passed: boolean
  readonly counted: boolean
  readonly tests_run: number
  readonly failing_tests: readonly string[]
  readonly checked_at: string
}

export interface PdlcApp {
  readonly id: string
  readonly workspace_id: string
  readonly name: string
  readonly repository: string
  readonly folder: string
  readonly default_branch: string
  readonly setup_command: string | null
  readonly check_command: string | null
  readonly junit_report_path: string | null
  readonly sandbox_image: string | null
  readonly timeout_seconds: number
  readonly owner_user_id: number | null
  readonly level: PdlcAppLevel
  readonly allow_forks: boolean
  readonly package_mirror_url: string | null
  readonly allow_public_registries: boolean
  readonly merge_enabled?: boolean
  readonly container_build_enabled?: boolean
  readonly dockerfile_path?: string | null
  readonly container_build_context?: string | null
  readonly container_build_command?: string | null
  readonly image_repository?: string | null
  readonly provenance_mode?: PdlcProvenanceMode
  readonly cosign_public_key_pem?: string | null
  readonly trusted_workflow_ref?: string | null
  readonly release_executor_name?: string | null
  readonly release_template_name?: string | null
  readonly release_digest_field?: string | null
  readonly release_resource?: string | null
  readonly release_paths?: readonly string[]
  readonly release_pass_if?: string | null
  readonly release_window_seconds?: number | null
  readonly runbook_path?: string | null
  readonly alert_rules_path?: string | null
  readonly alert_test_command?: string | null
  readonly service_labels?: readonly string[]
  readonly sensitive_paths: readonly string[]
  readonly main_baseline: PdlcMainBaseline | null
  readonly detected_config: Readonly<Record<string, unknown>> | null
  readonly created_at: string | null
  readonly updated_at: string | null
}

export interface PdlcAppCreate {
  name: string
  repository: string
  folder?: string
  default_branch?: string
  setup_command?: string | null
  check_command?: string | null
  junit_report_path?: string | null
  sandbox_image?: string | null
  timeout_seconds?: number | null
  allow_forks?: boolean
  package_mirror_url?: string | null
  allow_public_registries?: boolean
  merge_enabled?: boolean
  container_build_enabled?: boolean
  dockerfile_path?: string | null
  container_build_context?: string | null
  container_build_command?: string | null
  image_repository?: string | null
  provenance_mode?: PdlcProvenanceMode
  cosign_public_key_pem?: string | null
  trusted_workflow_ref?: string | null
  release_executor_name?: string | null
  release_template_name?: string | null
  release_digest_field?: string | null
  release_resource?: string | null
  release_paths?: string[]
  release_pass_if?: string | null
  release_window_seconds?: number | null
  runbook_path?: string | null
  alert_rules_path?: string | null
  alert_test_command?: string | null
  service_labels?: string[]
  sensitive_paths?: string[]
}

export type PdlcAppUpdate = Partial<Omit<PdlcAppCreate, 'repository' | 'folder'>>

export interface PdlcAppDetectResult {
  readonly repository: string
  readonly branch: string
  readonly folder: string
  readonly name?: string | null
  readonly setup_command: string | null
  readonly check_command: string | null
  readonly junit_report_path: string | null
  readonly sandbox_image: string | null
  readonly timeout_seconds?: number | null
  readonly dockerfile_path?: string | null
  readonly container_build_context?: string | null
  readonly container_build_command?: string | null
  readonly image_repository?: string | null
  readonly provenance_mode?: PdlcProvenanceMode | null
  readonly trusted_workflow_ref?: string | null
  readonly release_executor_name?: string | null
  readonly release_template_name?: string | null
  readonly release_digest_field?: string | null
  readonly release_resource?: string | null
  readonly release_paths?: readonly string[]
  readonly release_pass_if?: string | null
  readonly release_window_seconds?: number | null
  readonly runbook_path?: string | null
  readonly alert_rules_path?: string | null
  readonly alert_test_command?: string | null
  readonly service_labels?: readonly string[]
  readonly observability?: {
    readonly runbook?: string | null
    readonly alert_rules?: string | null
    readonly alert_test_command?: string | null
    readonly service_labels?: readonly string[]
  } | null
  readonly release?: {
    readonly image_repository?: string | null
    readonly provenance_mode?: PdlcProvenanceMode | null
    readonly trusted_workflow_ref?: string | null
    readonly executor?: string | null
    readonly template?: string | null
    readonly digest_field?: string | null
    readonly resource?: string | null
    readonly paths?: readonly string[]
    readonly pass_if?: string | null
    readonly window_seconds?: number | null
  } | null
  readonly sensitive_paths?: readonly string[]
  readonly source?: string
  readonly notes?: readonly string[]
}

export type PdlcDetectedApp = PdlcAppDetectResult

export interface PdlcVerifyTraceableResponse {
  readonly status: 'running' | 'completed'
  readonly run_id: string
  readonly app_id?: string
  readonly commit?: string
  readonly verified?: boolean
  readonly promoted?: boolean
  readonly app?: PdlcApp
  readonly check?: PdlcAlertRulesInfo
}

export interface PdlcVerifyReleasableChecks {
  readonly level_eligible: boolean
  readonly provenance_configured: boolean
  readonly executor_ready: boolean
  readonly rollback_enforced_by_contract: boolean
}

export interface PdlcVerifyReleasableResponse {
  readonly verified: boolean
  readonly promoted: boolean
  readonly reasons: readonly string[]
  readonly checks: PdlcVerifyReleasableChecks
  readonly app: PdlcApp
}

export interface PdlcBranchProtection {
  readonly app_id: string
  readonly repository: string
  readonly branch: string
  readonly status: 'protected' | 'not protected'
  readonly protected: boolean
  readonly requires_check: boolean
  readonly requires_our_app: boolean
  readonly expected_check_name: string
  readonly expected_app_id: number | null
  readonly missing_reasons: readonly string[]
}

export interface PdlcBaselineStatus {
  readonly app_id: string
  readonly run_id: string
  readonly status: 'running' | 'idle'
  readonly commit: string | null
  readonly level: PdlcAppLevel
  readonly baseline: PdlcMainBaseline | null
}

export interface PdlcBaselineResponse {
  readonly status: 'running' | 'completed'
  readonly run_id: string
  readonly app_id?: string
  readonly commit?: string
  readonly app?: PdlcApp
  readonly baseline?: PdlcMainBaseline
}

export interface PdlcApprovalPolicy {
  readonly policy: PdlcApprovalPolicyValue
  readonly is_default: boolean
  readonly updated_by: number | null
  readonly updated_at: string | null
  readonly asker_may_approve_standard: boolean
  readonly asker_may_approve_sensitive: boolean
  readonly sensitive_approvals_needed: number
}

export interface PdlcGithubLink {
  readonly user_id: number
  readonly github_login: string
  readonly github_user_id: number | null
  readonly verified_at: string | null
  readonly created_at: string | null
}

export interface PdlcGithubLinkResponse {
  readonly linked: boolean
  readonly link: PdlcGithubLink | null
}

export interface PdlcWorkflowSummary {
  readonly installed: boolean
  readonly definition_id: string | null
  readonly version: number | null
  readonly runs_version: number | null
  readonly waits_for_confirmation: boolean
}

export interface PdlcModuleStatus {
  readonly enabled: boolean
  readonly module_id: string
  readonly source: string
  readonly reason: string | null
  readonly sandboxes_enabled: boolean
  readonly webhook_triggers_allowed: boolean
  readonly workflow: PdlcWorkflowSummary
  readonly ticket_workflow?: PdlcWorkflowSummary
  readonly release_workflow?: PdlcWorkflowSummary
}

export type PdlcChangesStatus = PdlcModuleStatus

export interface PdlcChangeSummary {
  readonly run_id: string
  readonly workflow_kind?: PdlcWorkflowKind
  readonly ticket_id?: number | null
  readonly title: string
  readonly about: string
  readonly state: string
  readonly outcome: string | null
  readonly started_at: string | null
  readonly ended_at: string | null
  readonly pr_url: string | null
  readonly repo: string | null
  readonly pull: number | null
  readonly commit: string | null
  readonly branch: string | null
  readonly risk_tier: PdlcRiskTier | null
  readonly check_outcome: PdlcCheckOutcome | null
  readonly github_check_posted: boolean
}

export interface PdlcRiskInfo {
  readonly state: string | null
  readonly tier: PdlcRiskTier | null
  readonly is_sensitive: boolean | null
  readonly reasons: readonly string[]
  readonly changed_tests: readonly string[]
  readonly error: string | null
}

export interface PdlcCheckInfo {
  readonly state: string | null
  readonly outcome: PdlcCheckOutcome | null
  readonly passed: boolean | null
  readonly counted: boolean | null
  readonly commit: string | null
  readonly tests_run: number | null
  readonly failed_count: number | null
  readonly failed_tests: readonly string[]
  readonly main_failed_tests: readonly string[]
  readonly new_failed_tests: readonly string[]
  readonly log: string
  readonly why: string | null
  readonly error: string | null
}

export interface PdlcApprovalItem {
  readonly card_id: number
  readonly step: string | null
  readonly by_id: number | null
  readonly by_name: string
  readonly at: string | null
  readonly reason: string | null
  readonly self_approved: boolean
  readonly policy_at_time: PdlcApprovalPolicyValue | null
  readonly confirmed_not_author: boolean
}

export interface PdlcPendingCard {
  readonly card_id: number
  readonly step: string | null
  readonly from: string
  readonly yours: boolean
  readonly why_not: string | null
  readonly still_needed: number
  readonly asker_may: boolean
  readonly unlinked_authors: readonly string[]
  readonly policy_at_time: PdlcApprovalPolicyValue | null
  readonly opened: string | null
}

export interface PdlcGithubCheckInfo {
  readonly posted: boolean
  readonly state: string | null
  readonly name: string | null
  readonly check_run_id: number | null
  readonly commit: string | null
  readonly branch: string | null
  readonly conclusion: string | null
  readonly html_url: string
  readonly why: string | null
  readonly error: string | null
}

export interface PdlcAuditRow {
  readonly id: number
  readonly action: string
  readonly actor_type: string
  readonly actor_id: number | null
  readonly actor_name: string | null
  readonly created_at: string | null
  readonly details: Readonly<Record<string, unknown>>
}

export interface PdlcTicketInfo {
  readonly id: number | null
  readonly number: string | null
  readonly title: string | null
  readonly status: string | null
}

export interface PdlcPeopleCard {
  readonly card_id: number
  readonly step: string | null
  readonly from: string
  readonly yours: boolean
  readonly why_not: string | null
  readonly does: string
  readonly opened: string | null
}

export interface PdlcAgreementInfo {
  readonly state: string | null
  readonly clear: boolean | null
  readonly cannot_do: boolean | null
  readonly question: string
  readonly acceptance_criteria: string
  readonly plan: string
  readonly approved: boolean
  readonly approval_state: string | null
  readonly pending_card?: PdlcPeopleCard | null
}

export interface PdlcCheckRoundItem {
  readonly round: number
  readonly state: string | null
  readonly commit: string | null
  readonly outcome: PdlcCheckOutcome | null
  readonly passed: boolean | null
  readonly cannot_do: boolean | null
  readonly summary: string
}

export interface PdlcReviewRoundItem {
  readonly round: number
  readonly state: string | null
  readonly passed: boolean | null
  readonly tests_added: boolean | null
  readonly findings: string
  readonly check_outcome: PdlcCheckOutcome | null
  readonly check_passed: boolean | null
  readonly fix_check_outcome?: PdlcCheckOutcome | null
  readonly fix_check_passed?: boolean | null
}

export interface PdlcRoundsInfo {
  readonly check_rounds: readonly PdlcCheckRoundItem[]
  readonly review_rounds: readonly PdlcReviewRoundItem[]
  readonly escalated: boolean
  readonly reason: string | null
  readonly escalation_card?: PdlcPeopleCard | null
}

export interface PdlcContainerBuildInfo {
  readonly state: string | null
  readonly outcome: PdlcBuildOutcome | null
  readonly passed: boolean | null
  readonly skipped: boolean | null
  readonly digest: string
  readonly oci_tar_sha256: string
  readonly dockerfile: string
  readonly context: string
  readonly log: string
  readonly error: string | null
}

export interface PdlcMergeInfo {
  readonly allowed: boolean | null
  readonly reason: string
  readonly ready: boolean
  readonly ready_state: string | null
  readonly merged: boolean
  readonly merge_state: string | null
  readonly sha: string | null
  readonly error: string | null
}

export interface PdlcAlertRulesInfo {
  readonly state: string | null
  readonly outcome: PdlcAlertRulesOutcome | null
  readonly passed: boolean | null
  readonly skipped: boolean | null
  readonly rules_checked: number | null
  readonly tests_run: number | null
  readonly runbook_found: boolean | null
  readonly log: string
  readonly why: string
  readonly error: string | null
}

export interface PdlcProvenanceInfo {
  readonly state?: string | null
  readonly verified?: boolean | null
  readonly mode?: string | null
  readonly verified_by?: string | null
  readonly repository?: string | null
  readonly commit?: string | null
  readonly digest?: string | null
  readonly image_ref?: string | null
  readonly workflow_ref?: string | null
  readonly issuer?: string | null
  readonly predicate_type?: string | null
  readonly builder_id?: string | null
  readonly why?: string
  readonly reason?: string | null
  readonly error?: string | null
}

export interface PdlcProposalSummary {
  readonly id: string
  readonly state: string
  readonly executor_id: string
  readonly risk: string | null
  readonly signed_by: readonly string[]
  readonly outcome_code: string | null
  readonly outcome_detail: string | null
  readonly updated_at: string | null
}

export interface PdlcIncidentLinkRecord {
  readonly link_id: string
  readonly release_id: string
  readonly link_kind: PdlcIncidentLinkKind
  readonly match_reason: string | null
  readonly linked_by: number | null
  readonly created_at: string | null
  readonly incident_room_id: string | null
  readonly room_title: string | null
  readonly room_kind: string | null
  readonly incident_task_id: number | null
  readonly task_title: string | null
  readonly task_status: string | null
}

export interface PdlcReleaseRecord {
  readonly id: string
  readonly workspace_id: string
  readonly app_id: string
  readonly app_name: string | null
  readonly repository: string | null
  readonly source_run_id: string | null
  readonly release_run_id: string | null
  readonly change_proposal_id: string | null
  readonly rollback_proposal_id: string | null
  readonly commit_sha: string
  readonly image_digest: string
  readonly image_ref: string | null
  readonly provenance_verified: boolean
  readonly provenance_summary: Readonly<Record<string, unknown>>
  readonly status: PdlcReleaseStatus
  readonly signed_by: readonly string[]
  readonly released_by: number | null
  readonly released_by_name: string | null
  readonly released_at: string | null
  readonly rolled_back_at: string | null
  readonly created_at: string | null
  readonly updated_at: string | null
  readonly proposal: PdlcProposalSummary | null
  readonly rollback: PdlcProposalSummary | null
  readonly incidents: readonly PdlcIncidentLinkRecord[]
}

export interface PdlcIncidentContextTestsSummary {
  readonly outcome: string | null
  readonly passed: boolean | null
  readonly tests_run: number | null
  readonly failed_count: number | null
}

export interface PdlcIncidentContextItem {
  readonly link_id: string
  readonly link_kind: PdlcIncidentLinkKind
  readonly match_reason: string | null
  readonly linked_at: string | null
  readonly release_id: string
  readonly run_id: string | null
  readonly source_run_id: string | null
  readonly release_run_id: string | null
  readonly change_proof_url: string | null
  readonly app_id: string
  readonly app_name: string
  readonly repository: string
  readonly commit_sha: string
  readonly image_digest: string
  readonly image_ref: string | null
  readonly release_status: PdlcReleaseStatus
  readonly released_at: string | null
  readonly rolled_back_at: string | null
  readonly approved_by: readonly string[]
  readonly signed_by: readonly string[]
  readonly tests_summary: PdlcIncidentContextTestsSummary | null
  readonly pr_url: string | null
}

export interface PdlcIncidentContextResponse {
  readonly room_id: string | null
  readonly task_id: number | null
  readonly items: readonly PdlcIncidentContextItem[]
}

export interface PdlcChangeProof {
  readonly run_id: string
  readonly definition_id: string
  readonly version: number
  readonly workflow_kind?: PdlcWorkflowKind
  readonly title: string
  readonly about: string
  readonly state: string
  readonly outcome: string | null
  readonly started_at: string | null
  readonly ended_at: string | null
  readonly started_by: string | null
  readonly pr_url: string | null
  readonly repo: string | null
  readonly pull: number | null
  readonly commit: string | null
  readonly branch: string | null
  readonly head_branch?: string | null
  readonly is_fork: boolean
  readonly newer_commit_available: boolean
  readonly latest_pr_commit: string | null
  readonly app: {
    readonly id: string
    readonly name: string
    readonly repository: string
    readonly folder: string
    readonly default_branch: string
    readonly level: PdlcAppLevel
  } | null
  readonly ticket?: PdlcTicketInfo | null
  readonly agreement?: PdlcAgreementInfo | null
  readonly rounds?: PdlcRoundsInfo | null
  readonly container_build?: PdlcContainerBuildInfo | null
  readonly alert_rules?: PdlcAlertRulesInfo | null
  readonly merge?: PdlcMergeInfo | null
  readonly provenance?: PdlcProvenanceInfo | null
  readonly releases?: readonly PdlcReleaseRecord[]
  readonly incidents?: readonly PdlcIncidentLinkRecord[]
  readonly risk: PdlcRiskInfo
  readonly check: PdlcCheckInfo
  readonly policy: {
    readonly policy: PdlcApprovalPolicyValue | null
    readonly asker_may_approve_standard: boolean | null
    readonly asker_may_approve_sensitive: boolean | null
    readonly sensitive_approvals_needed: number | null
  }
  readonly approvals: {
    readonly completed: readonly PdlcApprovalItem[]
    readonly pending: readonly PdlcPendingCard[]
    readonly unlinked_authors: readonly string[]
  }
  readonly github_check: PdlcGithubCheckInfo
  readonly audit_trail: readonly PdlcAuditRow[]
}

export interface ProvePrRequest {
  pr_url?: string
  app_id?: string
  repo?: string
  pull?: number
  expected_commit?: string
}

export interface TicketToMergeRequest {
  app_id: string
  ticket_id: number
}

const APPS = '/api/v1/pdlc/apps'
const PDLC = '/api/v1/pdlc'
const CHANGES = '/api/v1/pdlc/changes'
const RELEASES = '/api/v1/pdlc/releases'

export function listPdlcApps(): Promise<{ items: PdlcApp[]; total: number }> {
  return apiClient.get<{ items: PdlcApp[]; total: number }>(APPS)
}

export function getPdlcApp(appId: string): Promise<PdlcApp> {
  return apiClient.get<PdlcApp>(`${APPS}/${encodeURIComponent(appId)}`)
}

export function detectPdlcApp(body: {
  repository: string
  branch?: string
  folder?: string
}): Promise<PdlcAppDetectResult> {
  return apiClient.post<PdlcAppDetectResult>(`${APPS}/detect`, body)
}

export function createPdlcApp(body: PdlcAppCreate): Promise<PdlcApp> {
  return apiClient.post<PdlcApp>(APPS, body)
}

export function updatePdlcApp(appId: string, body: PdlcAppUpdate): Promise<PdlcApp> {
  return apiClient.patch<PdlcApp>(`${APPS}/${encodeURIComponent(appId)}`, body)
}

export function deletePdlcApp(appId: string): Promise<{ deleted: boolean; id: string }> {
  return apiClient.delete<{ deleted: boolean; id: string }>(`${APPS}/${encodeURIComponent(appId)}`)
}

export function runPdlcBaseline(
  appId: string,
  body: { commit: string; run_id?: string },
): Promise<PdlcBaselineResponse> {
  return apiClient.post<PdlcBaselineResponse>(`${APPS}/${encodeURIComponent(appId)}/baseline`, body)
}

export function getPdlcBaselineStatus(appId: string, runId: string): Promise<PdlcBaselineStatus> {
  return apiClient.get<PdlcBaselineStatus>(
    `${APPS}/${encodeURIComponent(appId)}/baseline/${encodeURIComponent(runId)}`,
  )
}

export function getPdlcProtection(appId: string): Promise<PdlcBranchProtection> {
  return apiClient.get<PdlcBranchProtection>(`${APPS}/${encodeURIComponent(appId)}/protection`)
}

export function getPdlcApprovalPolicy(): Promise<PdlcApprovalPolicy> {
  return apiClient.get<PdlcApprovalPolicy>(`${PDLC}/approval-policy`)
}

export function updatePdlcApprovalPolicy(policy: PdlcApprovalPolicyValue): Promise<PdlcApprovalPolicy> {
  return apiClient.put<PdlcApprovalPolicy>(`${PDLC}/approval-policy`, { policy })
}

export function getPdlcGithubLink(): Promise<PdlcGithubLinkResponse> {
  return apiClient.get<PdlcGithubLinkResponse>(`${PDLC}/github-link`)
}

export function updatePdlcGithubLink(github_login: string): Promise<PdlcGithubLinkResponse> {
  return apiClient.put<PdlcGithubLinkResponse>(`${PDLC}/github-link`, { github_login })
}

export function deletePdlcGithubLink(): Promise<{ deleted: boolean }> {
  return apiClient.delete<{ deleted: boolean }>(`${PDLC}/github-link`)
}

export function getPdlcStatus(): Promise<PdlcModuleStatus> {
  return apiClient.get<PdlcModuleStatus>(`${CHANGES}/status`)
}

export function listPdlcChanges(limit = 20): Promise<{ items: PdlcChangeSummary[]; total: number }> {
  return apiClient.get<{ items: PdlcChangeSummary[]; total: number }>(`${CHANGES}?limit=${limit}`)
}

export function getPdlcChange(runId: string, checkLatest = true): Promise<PdlcChangeProof> {
  const qs = checkLatest ? '' : '?check_latest=false'
  return apiClient.get<PdlcChangeProof>(`${CHANGES}/${encodeURIComponent(runId)}${qs}`)
}

export function startProvePr(body: ProvePrRequest): Promise<PdlcChangeProof> {
  return apiClient.post<PdlcChangeProof>(`${CHANGES}/prove`, body)
}

export function startTicketToMerge(body: TicketToMergeRequest): Promise<PdlcChangeProof> {
  return apiClient.post<PdlcChangeProof>(`${CHANGES}/from-ticket`, body)
}

export function answerPdlcCard(
  runId: string,
  cardId: number,
  body: { answer: 'yes' | 'no' | 'done'; reason?: string; not_an_author?: boolean },
): Promise<unknown> {
  return apiClient.post(
    `/api/workflow-runs/${encodeURIComponent(runId)}/cards/${cardId}/answer`,
    body,
  )
}

export function verifyPdlcAppTraceable(
  appId: string,
  body?: { commit?: string; run_id?: string },
): Promise<PdlcVerifyTraceableResponse> {
  return apiClient.post<PdlcVerifyTraceableResponse>(
    `${APPS}/${encodeURIComponent(appId)}/verify-traceable`,
    body ?? {},
  )
}

export function verifyPdlcAppReleasable(appId: string): Promise<PdlcVerifyReleasableResponse> {
  return apiClient.post<PdlcVerifyReleasableResponse>(
    `${APPS}/${encodeURIComponent(appId)}/verify-releasable`,
    {},
  )
}

export function startPdlcRelease(
  runId: string,
  body: { digest: string; app_id?: string; commit?: string },
): Promise<PdlcChangeProof> {
  return apiClient.post<PdlcChangeProof>(
    `${CHANGES}/${encodeURIComponent(runId)}/release`,
    body,
  )
}

export function listPdlcReleases(params?: {
  app_id?: string
  source_run_id?: string
  status?: PdlcReleaseStatus | string
  limit?: number
  offset?: number
}): Promise<{ items: PdlcReleaseRecord[]; total: number }> {
  const qs = new URLSearchParams()
  if (params?.app_id) qs.set('app_id', params.app_id)
  if (params?.source_run_id) qs.set('source_run_id', params.source_run_id)
  if (params?.status) qs.set('status', params.status)
  if (params?.limit !== undefined) qs.set('limit', String(params.limit))
  if (params?.offset !== undefined) qs.set('offset', String(params.offset))
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return apiClient.get<{ items: PdlcReleaseRecord[]; total: number }>(`${RELEASES}${suffix}`)
}

export function getPdlcRelease(releaseId: string): Promise<PdlcReleaseRecord> {
  return apiClient.get<PdlcReleaseRecord>(`${RELEASES}/${encodeURIComponent(releaseId)}`)
}

export function linkPdlcReleaseRollback(
  releaseId: string,
  rollbackProposalId: string,
): Promise<PdlcReleaseRecord> {
  return apiClient.post<PdlcReleaseRecord>(
    `${RELEASES}/${encodeURIComponent(releaseId)}/rollback`,
    { rollback_proposal_id: rollbackProposalId },
  )
}

export function linkPdlcReleaseIncident(
  releaseId: string,
  body: { incident_room_id?: string; incident_task_id?: number; match_reason?: string },
): Promise<{ created: boolean; link: PdlcIncidentLinkRecord | null }> {
  return apiClient.post<{ created: boolean; link: PdlcIncidentLinkRecord | null }>(
    `${RELEASES}/${encodeURIComponent(releaseId)}/incidents`,
    body,
  )
}

export function unlinkPdlcReleaseIncident(
  releaseId: string,
  linkId: string,
): Promise<{ deleted: boolean; release_id: string; link_id: string }> {
  return apiClient.delete<{ deleted: boolean; release_id: string; link_id: string }>(
    `${RELEASES}/${encodeURIComponent(releaseId)}/incidents/${encodeURIComponent(linkId)}`,
  )
}

export function getPdlcIncidentContext(params: {
  room_id?: string
  task_id?: number
}): Promise<PdlcIncidentContextResponse> {
  const qs = new URLSearchParams()
  if (params.room_id) qs.set('room_id', params.room_id)
  if (params.task_id !== undefined) qs.set('task_id', String(params.task_id))
  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  return apiClient.get<PdlcIncidentContextResponse>(`${PDLC}/incidents/context${suffix}`)
}

// ---------------------------------------------------------------------------
// PRD-323 Wave 2 — PR Review Bot (`/api/v1/pdlc/reviews/*`)
// ---------------------------------------------------------------------------

export type PdlcReviewSeverity = 'nit' | 'minor' | 'major' | 'blocker'
export type PdlcReviewBlockOn = 'none' | 'blocker' | 'major'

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
}

export interface PdlcStartReviewResponse {
  readonly run_id: string
  readonly repo: string
  readonly pull: number
  readonly commit: string
  readonly branch: string
  readonly pr_url: string
  readonly state: string
}

export interface PdlcReviewConfigResponse {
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

export function startPdlcReview(body: PdlcStartReviewRequest): Promise<PdlcStartReviewResponse> {
  return apiClient.post<PdlcStartReviewResponse>(`${REVIEWS}/start`, body)
}

export function getPdlcReviewConfig(repo: string): Promise<PdlcReviewConfigResponse> {
  const qs = new URLSearchParams({ repo: repo.trim() })
  return apiClient.get<PdlcReviewConfigResponse>(`${REVIEWS}/config?${qs.toString()}`)
}

export function validatePdlcReviewConfig(body: {
  yaml?: string
  config?: PdlcReviewBotConfig
}): Promise<PdlcValidateReviewConfigResponse> {
  return apiClient.post<PdlcValidateReviewConfigResponse>(`${REVIEWS}/validate-config`, body)
}
