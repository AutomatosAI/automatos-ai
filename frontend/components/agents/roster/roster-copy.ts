/**
 * PRD-290 §4.8 — the Roster's words, shared by the Classic and Studio pages. The status words, the pin mark
 * and New agent are the agent page's own (`page/agent-page-copy.ts`), so both screens say the same thing.
 */
import type { RosterFilter } from './roster-model'

export { NEW_AGENT, PINNED_MARK, VIEWER_CANNOT_CREATE } from '../page/agent-page-copy'

export const ROSTER_TITLE = 'Agent Management'
/** The head's one line of text (the Roster-Grid frame's). */
export const ROSTER_LEDE = "Your agents, what they're good at, and what they're doing."
export const ROSTER_EYEBROW = 'Workforce'
export const REFRESH = 'Refresh'
export const RETRY = 'Retry'
export const SEARCH_ROSTER = 'Search agents by name, job title, category or capabilities…'
export const STATUS_GROUP = 'Status'
export const VIEW_GROUP = 'View'
export const GRID = 'Grid'
export const LIST = 'List'
export const GRID_VIEW = 'Grid view'
export const LIST_VIEW = 'List view'
export const SECTIONS_LABEL = 'Agent Management sections'

export const FILTER_LABELS: Readonly<Record<RosterFilter, string>> = {
  all: 'All',
  active: 'Active',
  paused: 'Paused',
  attention: 'Needs attention',
}

export const LOADING_AGENTS = 'Loading agents...'
export const NO_AGENTS_TITLE = 'No agents found'
export const NO_AGENTS_BODY = 'Try adjusting your search or create a new agent.'
export const NO_CAPABILITIES = 'No capabilities assigned'
export const CAPABILITIES = 'Capabilities'
export const SUCCESS_RATE = 'Success Rate'
export const TASKS_COMPLETED = 'Tasks Completed'
export const NOT_AVAILABLE = 'N/A'
export const UNKNOWN_DATE = 'Unknown'

export function createdOn(date: string): string {
  return `Created: ${date}`
}

export function tasksLine(count: number): string {
  return `${count} tasks`
}

export function moreCapabilities(count: number): string {
  return `+${count} more`
}

export function agentsCount(count: number): string {
  return `${count} agent${count === 1 ? '' : 's'}`
}

/** Studio's error panel: the HTTP status, and where to look. */
export function agentsFailed(status: number): string {
  return `Agents failed to load (HTTP ${status}). Check the backend logs for`
}

export const CLASSIC_API_ERROR = (status: number | string) => `Agents API error (HTTP ${status})`
export const CLASSIC_FAILED_TITLE = 'Agents failed to load (backend error)'
export const CLASSIC_FAILED_BODY = 'The backend returned an error for the Agents endpoints. Check the backend logs for'
export const AGENTS_ROUTE_HINT = '/api/agents'
