/**
 * PRD-291 — the words of the agent page's shell: the list, the head, the tab row, the states and the leave
 * question's agent. The words every page says the same way (Save, the Save bar, Retry, read-only) are the
 * shared page parts' (`components/shared/page/page-copy.ts`). A tab keeps its own words in its own file.
 */
import { NOTHING_CHANGED, loadingWords, unsavedQuestion } from '@/components/shared/page/page-copy'
import type { AgentPageTab } from '@/lib/agents/agent-address'

export const AGENT_TAB_LABELS: Readonly<Record<AgentPageTab, string>> = {
  general: 'General',
  persona: 'Persona',
  capabilities: 'Capabilities',
  model: 'Model',
  tools: 'Tools',
  heartbeat: 'Heartbeat',
  activity: 'Activity',
}

// The list
export const LIST_LABEL = 'Agents'
export const ROSTER_LINK = 'Roster'
export const BACK_TO_ROSTER = 'Back to the Roster'
export const SEARCH_PLACEHOLDER = 'Search agents'
export const NEW_AGENT = 'New agent'
export const VIEWER_CANNOT_CREATE = 'Viewers have read-only access'
export const FOLD_LIST = 'Fold the agent list'
export const UNFOLD_LIST = 'Show the agent list'
export const PINNED_MARK = 'Pinned to Chat'
export const NO_MATCH = 'No agent matches.'
export const LIST_FAILED = 'The agent list did not load.'
export const SWITCH_AGENT = 'Switch agent'

export function agentCount(count: number): string {
  return `${count} ${count === 1 ? 'agent' : 'agents'}`
}

export function matchCount(shown: number, total: number): string {
  return `${shown} of ${total} match`
}

// Status (D9): the control offers Active and Paused; an agent that cannot run reads Error.
export const STATUS_ACTIVE = 'Active'
export const STATUS_PAUSED = 'Paused'
export const STATUS_ERROR = 'Error'

// The head
export const AGENT_SECTIONS = 'Agent sections'
export const UNSAVED_MARK = 'has unsaved changes'
export const HISTORY = 'History'
export const SESSION_MODEL_PREFIX = 'Session'

// The cannot-run band
export const CANNOT_RUN_LABEL = 'This agent cannot run'

// The states
export const LOADING_AGENT = loadingWords('the agent')
export const NOT_FOUND_TITLE = 'This agent no longer exists'
export const NOT_FOUND_BODY = 'It may have been deleted, or the link is not an agent’s address.'
export const GO_TO_ROSTER = 'Go to the Roster'
export const FAILED_TITLE = 'The agent didn’t load'
export const FAILED_BODY = `The server didn’t answer. ${NOTHING_CHANGED} Try again, or open another agent from the list.`

// The leave question
/** The agent named in the question; the New agent form has no name yet. */
export const THIS_AGENT = 'This agent'

export function leaveQuestion(agentName: string, tabs: readonly string[]): string {
  return unsavedQuestion(agentName || THIS_AGENT, tabs)
}
