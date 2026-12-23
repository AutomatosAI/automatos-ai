/**
 * A workspace's own prompts (PRD-307 §4.3): an agent's persona (Auto's included) and a Playbook step's prompt, under
 * /api/workspace-prompts/{kind}/{target}.
 *
 * Their versions, test cases and test runs answer in the stored prompts' shapes, so the functions of
 * `system-prompts.ts` serve both: pass them the address `workspacePromptId` gives in place of a stored prompt's id.
 */

import { apiClient } from '../api-client'

const BASE = '/api/workspace-prompts'

export type WorkspacePromptKind = 'agent_persona' | 'playbook_step'

/** The target of Auto's own words, whichever agent row Auto is in this workspace. */
export const AUTO_TARGET = 'auto'

export interface WorkspacePrompt {
  target_kind: WorkspacePromptKind
  /** An agent's id, or `<Playbook id>:<step>`. */
  target_id: string
  /** The agent's name, or the Playbook's and the step's. */
  name: string
  /** The words in use now. */
  content: string
  /** null: nothing has changed since versions began to be kept. */
  active_version_number: number | null
  draft_version_number: number | null
  version_count: number
  /** The values every test case gives. */
  case_keys: string[]
  max_chars: number
  /** The install makes a draft live only after a test in which every case passed. */
  needs_passing_test: boolean
}

/** The target of a Playbook's step: the Playbook's number (not its template id) and the step's id. */
export function stepTarget(playbookRowId: number, stepId: string): string {
  return `${playbookRowId}:${stepId}`
}

/** What the calls of `system-prompts.ts` name this prompt by: its address. */
export function workspacePromptId(kind: WorkspacePromptKind, target: string): string {
  return `${BASE}/${kind}/${encodeURIComponent(target)}`
}

/** The words in use and what a test case gives; `promptId` from `workspacePromptId`. */
export function getWorkspacePrompt(promptId: string): Promise<WorkspacePrompt> {
  return apiClient.request<WorkspacePrompt>(promptId)
}
