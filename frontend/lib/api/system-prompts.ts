/**
 * The stored prompts (PRD-294): a system admin's routes under /api/admin/prompts.
 *
 * Saving makes a draft; Make live, Roll back and Reset to default each want a one-line reason
 * (at most REASON_MAX_CHARS). A refused version answers 422 with the sentence to show.
 */

import { apiClient } from '../api-client'

const BASE = '/api/admin/prompts'

export const REASON_MAX_CHARS = 200

export interface PromptVersion {
  id: string
  version_number: number
  content: string
  change_note: string | null
  status: 'draft' | 'active' | 'archived'
  created_by: string | null
  created_at: string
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
  created_at: string
  updated_at: string
}

export interface PromptCategory {
  category: string
  count: number
}

export interface PromptChange {
  id: string
  action: 'make_live' | 'roll_back' | 'reset' | 'harness'
  from_version: number | null
  to_version: number
  reason: string
  /** users.id of the person; null is the system. */
  made_by: number | null
  made_at: string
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
  return apiClient.request<StoredPrompt>(`${BASE}/${promptId}`)
}

export function listVersions(promptId: string): Promise<PromptVersion[]> {
  return apiClient.request<PromptVersion[]>(`${BASE}/${promptId}/versions`)
}

export function listChanges(promptId: string): Promise<PromptChange[]> {
  return apiClient.request<PromptChange[]>(`${BASE}/${promptId}/changes`)
}

export function saveDraft(promptId: string, content: string, changeNote: string | null): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${BASE}/${promptId}/versions`, {
    method: 'POST',
    body: JSON.stringify({ content, change_note: changeNote }),
  })
}

export function makeLive(promptId: string, versionId: string, reason: string): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${BASE}/${promptId}/versions/${versionId}/activate`, {
    method: 'POST',
    body: JSON.stringify({ reason }),
  })
}

export function rollBack(promptId: string, versionId: string, reason: string): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${BASE}/${promptId}/rollback`, {
    method: 'POST',
    body: JSON.stringify({ version_id: versionId, reason }),
  })
}

export function resetToDefault(promptId: string, reason: string): Promise<PromptVersion> {
  return apiClient.request<PromptVersion>(`${BASE}/${promptId}/reset`, {
    method: 'POST',
    body: JSON.stringify({ reason }),
  })
}

export function deleteDraft(promptId: string, versionId: string): Promise<null> {
  return apiClient.request<null>(`${BASE}/${promptId}/versions/${versionId}`, { method: 'DELETE' })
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

export type PromptTestRunState = 'queued' | 'running' | 'done' | 'failed'

export interface PromptTestCheckResult {
  check: 'must_contain' | 'must_not_contain' | 'expectation'
  text: string
  passed: boolean
  /** The judge's one line, for an expectation. */
  why: string | null
}

export interface PromptTestAnswer {
  answer: string
  passed: boolean
  checks: PromptTestCheckResult[]
}

export interface PromptTestCaseResult {
  case_id: string
  name: string
  input: Record<string, string>
  draft: PromptTestAnswer
  /** Null when no version was live to compare with. */
  live: PromptTestAnswer | null
  changed: boolean
}

/** One Test of a draft against the live version, through the call site's model route. */
export interface PromptTestRun {
  id: string
  prompt_id: string
  draft_version_id: string
  live_version_id: string | null
  route_service: string
  route_provider: string | null
  route_model: string | null
  /** users.id of the person who started it; null is the system. */
  started_by: number | null
  started_at: string
  state: PromptTestRunState
  cases_run: number
  answers_changed: number
  draft_passed: number
  draft_failed: number
  live_passed: number
  live_failed: number
  total_cost: number
  results: PromptTestCaseResult[]
}

export function listTestCases(promptId: string): Promise<PromptTestCase[]> {
  return apiClient.request<PromptTestCase[]>(`${BASE}/${promptId}/cases`)
}

export function addTestCase(promptId: string, testCase: PromptTestCaseInput): Promise<PromptTestCase> {
  return apiClient.request<PromptTestCase>(`${BASE}/${promptId}/cases`, {
    method: 'POST',
    body: JSON.stringify(testCase),
  })
}

export function editTestCase(promptId: string, caseId: string, testCase: PromptTestCaseInput): Promise<PromptTestCase> {
  return apiClient.request<PromptTestCase>(`${BASE}/${promptId}/cases/${caseId}`, {
    method: 'PUT',
    body: JSON.stringify(testCase),
  })
}

export function deleteTestCase(promptId: string, caseId: string): Promise<null> {
  return apiClient.request<null>(`${BASE}/${promptId}/cases/${caseId}`, { method: 'DELETE' })
}

/** Two versions and their line diff; by default the live version against the newest draft. */
export function compareVersions(promptId: string, baseId?: string, otherId?: string): Promise<PromptComparison> {
  const params = new URLSearchParams()
  if (baseId) params.set('base', baseId)
  if (otherId) params.set('other', otherId)
  const query = params.toString()
  return apiClient.request<PromptComparison>(`${BASE}/${promptId}/compare${query ? `?${query}` : ''}`)
}
