/**
 * The stored prompts (PRD-294): a system admin's routes under /api/admin/prompts.
 *
 * Saving makes a draft; Make live, Roll back and Reset to default each want a one-line reason
 * (at most REASON_MAX_CHARS). A refused version answers 422 with the sentence to show.
 *
 * The functions that take a prompt take a stored prompt's id, or the address of one of a workspace's own prompts
 * (`workspacePromptId` in `workspace-prompts.ts`, PRD-307): its routes answer in the same shapes.
 */

import { apiClient } from '../api-client'

const BASE = '/api/admin/prompts'

export const REASON_MAX_CHARS = 200

/** Where a prompt's routes are: under the stored prompts, or at the address a workspace's own prompt is named by. */
function at(promptId: string): string {
  return promptId.startsWith('/') ? promptId : `${BASE}/${promptId}`
}

export interface PromptVersionAim {
  problem: string
  predicted: string[]
}

export interface PromptVersion {
  id: string
  version_number: number
  content: string
  change_note: string | null
  aim?: PromptVersionAim | null
  status: 'draft' | 'active' | 'archived'
  created_by: string | null
  /** The display name of the person who saved it; null when the system did, or the person no longer exists. */
  created_by_name?: string | null
  created_at: string
  /** The latest test run on this exact version; null when it was never tested. */
  latest_run: PromptTestRunSummary | null
}

export interface StoredPrompt {
  id: string
  slug: string
  display_name: string
  category: string
  description: string | null
  /** The names the code fills in, shown as chips. */
  placeholders: string[]
  max_chars: number
  is_active: boolean
  active_version_number: number | null
  active_content: string | null
  draft_version_number: number | null
  version_count: number
  /** The install makes a draft live only after a test in which every case passed (PRD-307). */
  needs_passing_test?: boolean
  created_at: string
  updated_at: string
}

export interface PromptCategory {
  category: string
  count: number
}

export interface PromptChange {
  id: string
  /** `edit`: a workspace's own prompt changed where its words are edited, not through its versions. */
  action: 'make_live' | 'roll_back' | 'reset' | 'harness' | 'edit'
  from_version: number | null
  to_version: number
  /** Empty for an `edit`: nobody was asked. */
  reason: string
  /** users.id of the person; null is the system. */
  made_by: number | null
  /** The person's display name; null is the system, or a person who no longer exists. */
  made_by_name?: string | null
  made_at: string
  /** Made live with no finished test run on that version. */
  without_test: boolean
}

export interface PromptDiffLine {
  kind: 'same' | 'added' | 'removed'
  text: string
}

export interface PromptComparison {
  base: PromptVersion
  other: PromptVersion
  lines: PromptDiffLine[]
}

export function listPrompts(filters: { category?: string | null; search?: string }): Promise<StoredPrompt[]> {
  const params = new URLSearchParams()
  if (filters.category) params.set('category', filters.category)
  if (filters.search) params.set('search', filters.search)
  const query = params.toString()
  return apiClient.request<StoredPrompt[]>(query ? `${BASE}?${query}` : BASE)
}

export function listCategories(): Promise<PromptCategory[]> {
  return apiClient.request<PromptCategory[]>(`${BASE}/categories`)
}

export function getPrompt(promptId: string): Promise<StoredPrompt> {
  return apiClient.request<StoredPrompt>(at(promptId))
}

export function listVersions(promptId: string): Promise<PromptVersion[]> {
  return apiClient.request<PromptVersion[]>(`${at(promptId)}/versions`)
}

export function listChanges(promptId: string): Promise<PromptChange[]> {
  return apiClient.request<PromptChange[]>(`${at(promptId)}/changes`)
}

export function saveDraft(promptId: string, content: string, changeNote: string | null): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${at(promptId)}/versions`, {
    method: 'POST',
    body: JSON.stringify({ content, change_note: changeNote }),
  })
}

export function makeLive(promptId: string, versionId: string, reason: string): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${at(promptId)}/versions/${versionId}/activate`, {
    method: 'POST',
    body: JSON.stringify({ reason }),
  })
}

export function rollBack(promptId: string, versionId: string, reason: string): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${at(promptId)}/rollback`, {
    method: 'POST',
    body: JSON.stringify({ version_id: versionId, reason }),
  })
}

export function resetToDefault(promptId: string, reason: string): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${at(promptId)}/reset`, {
    method: 'POST',
    body: JSON.stringify({ reason }),
  })
}

export function deleteDraft(promptId: string, versionId: string): Promise<null> {
  return apiClient.request<null>(`${at(promptId)}/versions/${versionId}`, { method: 'DELETE' })
}

export function clearHarnessNote(promptId: string, versionId: string): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${at(promptId)}/versions/${versionId}/note`, { method: 'DELETE' })
}

/**
 * A prompt's test case (PRD-294 §4.5). `input` holds the values the code fills in, by placeholder
 * name; for a section of Auto's prompt, `message` is the chat message. At least one check is required.
 * A name the prompt does not take is refused with 422 and the sentence to show; a name in use, 409.
 */
export interface PromptTestCaseInput {
  name: string
  input: Record<string, string>
  must_contain: string[]
  must_not_contain: string[]
  expectation: string | null
}

export interface PromptTestCase extends PromptTestCaseInput {
  id: string
  /** Written by the seed as a starter case; once deleted it stays deleted. */
  seeded: boolean
  /** users.id of the person who added it; null is the seed. */
  created_by: number | null
  created_at: string
  updated_at: string
}

/** queued and running: keep reading the run; done and failed: it has ended. */
export type PromptTestRunState = 'queued' | 'running' | 'done' | 'failed'

export interface PromptTestCheckResult {
  check: 'must_contain' | 'must_not_contain' | 'expectation'
  text: string
  passed: boolean
  /** Why a check failed; for an expectation, the judge's one line either way. */
  why: string | null
}

export interface PromptTestToolCall {
  name: string
  arguments: string
}

export interface PromptTestAnswer {
  /** The model's text, then one `[tool call] name arguments` line per tool call (shown, never run). */
  answer: string
  tool_calls: PromptTestToolCall[]
  passed: boolean
  /** The one sentence of a case whose model call failed (it then has no checks). */
  error: string | null
  /** True when the model stopped at its output limit (PRD-317 §5.1). */
  cut?: boolean
  checks: PromptTestCheckResult[]
}

export interface PromptTestCaseResult {
  case_id: string
  name: string
  input: Record<string, string>
  draft: PromptTestAnswer
  live: PromptTestAnswer | null
  changed: boolean
}

export interface PromptTestRoute {
  service: string
  provider: string | null
  model: string | null
}

/** One Test of a draft against the live version, without its per-case results. */
export interface PromptTestRunSummary {
  id: string
  state: PromptTestRunState
  draft_version_id: string
  draft_version_number: number | null
  live_version_id: string | null
  live_version_number: number | null
  /** Where the answers were asked: the call site's service, provider and model. */
  route: PromptTestRoute
  /** users.id of the person who started it; null is the system. */
  started_by: number | null
  /** The person's display name; null is the system, or a person who no longer exists. */
  started_by_name?: string | null
  started_at: string
  finished_at: string | null
  /** Why a failed run failed, one sentence. */
  error: string | null
  cases_run: number
  answers_changed: number
  draft_passed: number
  draft_failed: number
  live_passed: number
  live_failed: number
  /** USD: the sum of the run's usage rows, answers and judgements alike. */
  total_cost: number
}

export interface PromptTestRun extends PromptTestRunSummary {
  results: PromptTestCaseResult[]
}

/** What a run would do before it starts. `estimated_cost` is null when no earlier run gives one; `basis` says why. */
export interface PromptTestEstimate {
  cases: number
  answer_calls: number
  /** At most: an expectation is judged only when its answer came back. */
  judge_calls: number
  model_calls: number
  route: PromptTestRoute
  judge_route: PromptTestRoute
  estimated_cost: number | null
  runs_used: number
  basis: string
}

/** Estimate a run of a draft. A run that cannot start answers 422 with the sentence to show. */
export function estimateTestRun(promptId: string, versionId: string): Promise<PromptTestEstimate> {
  const params = new URLSearchParams({ version_id: versionId })
  return apiClient.request<PromptTestEstimate>(`${at(promptId)}/runs/estimate?${params.toString()}`)
}

/** Start testing a draft against the live version: answers at once, queued. 409 while one is queued or running. */
export function startTestRun(promptId: string, versionId: string): Promise<PromptTestRunSummary> {
  return apiClient.request<PromptTestRunSummary>(`${at(promptId)}/runs`, {
    method: 'POST',
    body: JSON.stringify({ version_id: versionId }),
  })
}

export function listTestRuns(promptId: string): Promise<PromptTestRunSummary[]> {
  return apiClient.request<PromptTestRunSummary[]>(`${at(promptId)}/runs`)
}

export function getTestRun(promptId: string, runId: string): Promise<PromptTestRun> {
  return apiClient.request<PromptTestRun>(`${at(promptId)}/runs/${runId}`)
}

export function listTestCases(promptId: string): Promise<PromptTestCase[]> {
  return apiClient.request<PromptTestCase[]>(`${at(promptId)}/cases`)
}

export function addTestCase(promptId: string, testCase: PromptTestCaseInput): Promise<PromptTestCase> {
  return apiClient.request<PromptTestCase>(`${at(promptId)}/cases`, {
    method: 'POST',
    body: JSON.stringify(testCase),
  })
}

export function editTestCase(promptId: string, caseId: string, testCase: PromptTestCaseInput): Promise<PromptTestCase> {
  return apiClient.request<PromptTestCase>(`${at(promptId)}/cases/${caseId}`, {
    method: 'PUT',
    body: JSON.stringify(testCase),
  })
}

export function deleteTestCase(promptId: string, caseId: string): Promise<null> {
  return apiClient.request<null>(`${at(promptId)}/cases/${caseId}`, { method: 'DELETE' })
}

/** Two versions and their line diff; by default the live version against the newest draft. */
export function compareVersions(promptId: string, baseId?: string, otherId?: string): Promise<PromptComparison> {
  const params = new URLSearchParams()
  if (baseId) params.set('base', baseId)
  if (otherId) params.set('other', otherId)
  const query = params.toString()
  return apiClient.request<PromptComparison>(`${at(promptId)}/compare${query ? `?${query}` : ''}`)
}
