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

/** Two versions and their line diff; by default the live version against the newest draft. */
export function compareVersions(promptId: string, baseId?: string, otherId?: string): Promise<PromptComparison> {
  const params = new URLSearchParams()
  if (baseId) params.set('base', baseId)
  if (otherId) params.set('other', otherId)
  const query = params.toString()
  return apiClient.request<PromptComparison>(`${BASE}/${promptId}/compare${query ? `?${query}` : ''}`)
}
