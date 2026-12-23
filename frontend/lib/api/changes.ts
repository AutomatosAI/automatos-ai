/**
 * PRD-316 §5 — the changes on a ticket (`/api/v1/changes`) and a person's approval keys (`/api/v1/approver-keys`).
 */
import { apiClient } from '@/lib/api-client'
import type { ApprovalTerms, Risk } from '@/lib/changes/approval'
import type { SignatureParts } from '@/lib/changes/passkeys'

export type ChangeState =
  | 'requested' | 'drafted' | 'signed' | 'applying' | 'applied' | 'held' | 'verified' | 'rolling_back' | 'rolled_back'
  | 'rollback_blocked' | 'refused' | 'declined' | 'expired'

/** What was asked for: a template of the Executor's and its values. */
export interface AskedChange {
  readonly ticket: string
  readonly option: string
  readonly template: string
  readonly params: Readonly<Record<string, string | number>>
  readonly resource: string
  readonly paths: readonly string[]
  readonly pass_if: string
  readonly window_seconds: number
  readonly blast_radius: string
}

export interface ChangeExecutorView {
  readonly id: string
  readonly last_seen_at: string | null
  /** It has not asked for work for longer than any timer it should be on. */
  readonly quiet: boolean
  readonly paused: boolean
}

export interface ChangeStep {
  readonly state: ChangeState
  readonly at: string
  readonly by: string
  /** The person's name, when a person did it. */
  readonly name: string | null
  readonly code: string | null
  readonly detail: string | null
}

export interface ChangeSummary {
  readonly id: string
  readonly task_id: number | null
  readonly state: ChangeState
  readonly asked: AskedChange
  readonly asked_by: { readonly agent: string | null; readonly person: string | null }
  readonly executor: ChangeExecutorView
  readonly risk: Risk | null
  readonly hash: string | null
  readonly approval_grant_id: number | null
  readonly signatures: readonly { readonly keyid: string; readonly name: string | null; readonly at: string }[]
  readonly signers_needed: number
  readonly approval_ends_at: number | null
  /** The Executor has been given the signed approval, so taking it back may be too late. */
  readonly collected: boolean
  readonly outcome: { readonly code: string | null; readonly detail: string | null }
  readonly history: readonly ChangeStep[]
  readonly created_at: string | null
}

export interface SigningKey {
  readonly keyid: string
  readonly credential_id: string
  readonly name: string
  /** Why the Executor would refuse this key for this change; null when it would not. */
  readonly problem: string | null
}

/** What this person needs to sign the change. */
export interface SigningPart extends ApprovalTerms {
  /** Why this person may not sign it, whichever key they use; null when they may. */
  readonly why_not: string | null
  readonly site: string
  readonly keys: readonly SigningKey[]
}

export interface ChangeDetail extends ChangeSummary {
  readonly document: string | null
  /** Null while nothing waits for a signature, or when this person approves nothing here. */
  readonly signing: SigningPart | null
}

export interface TemplateParam {
  readonly name: string
  readonly type: 'int' | 'enum' | 'string'
  readonly min?: number | null
  readonly max?: number | null
  readonly values?: readonly string[] | null
  readonly pattern?: string | null
  readonly max_length?: number | null
}

export interface ChangeTemplate {
  readonly name: string
  readonly risk: Risk
  readonly resources: readonly string[]
  readonly path_globs: readonly string[]
  readonly params: readonly TemplateParam[]
  readonly pass_if: { readonly ops: readonly string[]; readonly threshold_min: string; readonly threshold_max: string }
  readonly window_seconds: { readonly min: number; readonly max: number }
}

export interface ChangeOptions {
  readonly executors: readonly (ChangeExecutorView & { readonly templates: readonly ChangeTemplate[] })[]
}

export interface AskForChange {
  readonly task_id: number
  readonly executor_id: string
  readonly template: string
  readonly params: Readonly<Record<string, string | number>>
  readonly resource: string
  readonly paths: readonly string[]
  readonly pass_if: string
  readonly window_seconds: number
  readonly blast_radius: string
}

export interface SignedApproval extends SignatureParts {
  readonly keyid: string
  readonly payload: string
}

export interface ApproverKey {
  readonly id: string
  readonly keyid: string
  /** The passkey's own id, so a device that already holds it is not asked for another. */
  readonly credential_id: string
  readonly name: string
  /** Whether Apple, Google or another service may copy it between its owner's devices. */
  readonly synced: boolean
  readonly public_key: string
  readonly subject: string
  readonly created_at: string | null
  readonly last_used_at: string | null
  /** The Executors whose configuration lists it. */
  readonly known_to: readonly string[]
}

export interface ApproverKeys {
  readonly keys: readonly ApproverKey[]
  /** The Executors connected to this workspace. */
  readonly executors: readonly string[]
  readonly site: string
  /** The server's clock, in Unix seconds. */
  readonly now: number
  readonly workspace: string
  readonly subject: string
}

export interface NewApproverKey extends SignatureParts {
  readonly name: string
  readonly public_key: string
  readonly credential_id: string
  readonly issued_at: number
}

const CHANGES = '/api/v1/changes'
const KEYS = '/api/v1/approver-keys'
const at = (changeId: string) => `${CHANGES}/${encodeURIComponent(changeId)}`

export async function listTicketChanges(taskId: number): Promise<readonly ChangeSummary[]> {
  return (await apiClient.get<{ changes: ChangeSummary[] }>(`${CHANGES}?task_id=${taskId}`)).changes
}

export async function getChange(changeId: string): Promise<ChangeDetail> {
  return (await apiClient.get<{ change: ChangeDetail }>(at(changeId))).change
}

export function getChangeOptions(): Promise<ChangeOptions> {
  return apiClient.get<ChangeOptions>(`${CHANGES}/options`)
}

export async function askForChange(wanted: AskForChange): Promise<ChangeSummary> {
  return (await apiClient.post<{ change: ChangeSummary }>(CHANGES, wanted)).change
}

export async function signChange(changeId: string, approval: SignedApproval): Promise<ChangeSummary> {
  return (await apiClient.post<{ change: ChangeSummary }>(`${at(changeId)}/sign`, approval)).change
}

export async function declineChange(changeId: string): Promise<ChangeSummary> {
  return (await apiClient.post<{ change: ChangeSummary }>(`${at(changeId)}/decline`)).change
}

export function listApproverKeys(): Promise<ApproverKeys> {
  return apiClient.get<ApproverKeys>(KEYS)
}

export async function addApproverKey(key: NewApproverKey): Promise<ApproverKey> {
  return (await apiClient.post<{ key: ApproverKey }>(KEYS, key)).key
}

export function removeApproverKey(id: string): Promise<{ removed: string }> {
  return apiClient.delete<{ removed: string }>(`${KEYS}/${encodeURIComponent(id)}`)
}
