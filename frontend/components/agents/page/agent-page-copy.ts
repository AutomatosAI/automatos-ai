/**
 * PRD-291 — the words of the agent page's shell: the list, the head, the tab row, the states, the Save bar
 * and the leave question. A tab keeps its own words in its own file.
 */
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
/** PRD-290 D4: stored `paused` is set only by a module, while it is off in this workspace. */
export const STATUS_MODULE_PAUSED = 'Paused: its module is off'
export const STATUS_ERROR = 'Error'

// The head
export const SAVE = 'Save'
export const SAVING = 'Saving…'
export const READ_ONLY = 'You have read-only access.'
export const AGENT_SECTIONS = 'Agent sections'
export const UNSAVED_MARK = 'has unsaved changes'
export const SESSION_MODEL_PREFIX = 'Session'

// The cannot-run band
export const CANNOT_RUN_LABEL = 'This agent cannot run'

// The states
export const LOADING_AGENT = 'Loading the agent…'
export const NOT_FOUND_TITLE = 'This agent no longer exists'
export const NOT_FOUND_BODY = 'It may have been deleted, or the link is not an agent’s address.'
export const GO_TO_ROSTER = 'Go to the Roster'
export const FAILED_TITLE = 'The agent didn’t load'
export const FAILED_BODY = 'The server didn’t answer. Nothing was changed. Try again, or open another agent from the list.'
export const RETRY = 'Retry'
/** An empty value, as a viewer reads it. */
export const NOT_SET = '—'

// The Save bar
export const UNSAVED_CHANGES = 'Unsaved changes'
export const DISCARD = 'Discard'

export function unsavedOn(tabs: readonly string[]): string {
  return tabs.length ? `on ${joinWords(tabs)}` : ''
}

// The leave question
export const LEAVE_TITLE = 'Leave with unsaved changes?'
export const STAY = 'Stay'

export function leaveQuestion(agentName: string, tabs: readonly string[]): string {
  const where = tabs.length ? ` on ${joinWords(tabs)}` : ''
  return `${agentName || 'This agent'} has unsaved changes${where}. Save them before you leave?`
}

// Saving
export const SAVED = 'Saved'
export const EVERYTHING_ELSE_SAVED = 'Everything else was saved.'

/** "A", "A and B", "A, B and C". */
export function joinWords(words: readonly string[]): string {
  if (words.length <= 1) return words.join('')
  return `${words.slice(0, -1).join(', ')} and ${words[words.length - 1]}`
}

export interface PartFailure {
  readonly label: string
  /** The server's own sentence when it refused the change (a 4xx); null for any other failure. */
  readonly reason: string | null
}

function oneFailure({ label, reason }: PartFailure): string {
  const why = reason ? `: ${reason.replace(/\.+$/, '')}` : ''
  return `${label} was not saved${why}.`
}

/** The sentence a Save that failed reports: each failed part by name, and whether the rest was saved. */
export function notSavedMessage(failures: readonly PartFailure[], savedCount: number): string {
  const rest = savedCount > 0 ? [EVERYTHING_ELSE_SAVED] : []
  return [...failures.map(oneFailure), ...rest].join(' ')
}
