/**
 * PRD-291 §4.8 — the Roster's words, shared by the Classic and Studio pages. The status words, the pin mark
 * and New agent are the agent page's own (`page/agent-page-copy.ts`), so both screens say the same thing.
 */
import { formatPercent } from '../page/tabs/activity/performance-model'
import type { RosterFilter } from './roster-model'

export { NEW_AGENT, PINNED_MARK, VIEWER_CANNOT_CREATE } from '../page/agent-page-copy'

/** Over each page's own name (Roster, Org Chart, Skills): the menu entry they are under (PRD-315 8.1). */
export const AGENTS_NAME = 'Agent Management'
/** The head's one line of text (the Roster-Grid frame's). */
export const ROSTER_LEDE = "Your agents, what they're good at, and what they're doing."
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

const PERCENT = 100

/** "Ran 2h ago". */
export function ranLine(when: string): string {
  return `Ran ${when}`
}

export function lastRunTitle(when: string): string {
  return `Last run: ${when}`
}

export function tasksLine(count: number): string {
  return `${count} ticket${count === 1 ? '' : 's'}`
}

/** "96% success", from a rate of 0 to 1. */
export function successLine(rate: number): string {
  return `${formatPercent(rate * PERCENT)} success`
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
