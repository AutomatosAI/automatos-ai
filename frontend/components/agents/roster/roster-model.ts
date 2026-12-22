/**
 * PRD-291 §4.8 — the Roster's entries, filters and lines, as pure functions.
 *
 * Each agent carries the status word the agent page gives it (D9: Active; Paused for any stored status that
 * is not active; Error while it cannot run, for either read of §4.2), its reasons, and whether it is pinned
 * to Chat. The page's own model decides all three (`page/cannot-run-model.ts`), so the Roster and the page
 * never disagree. The status pills split the Roster by that word: Active, Paused, and Needs attention (the
 * agents that read Error), which is offered only while its count is above zero.
 */
import type { CannotRunRead } from '@/components/settings/models/agents/agent-move-types'
import { getAgentCategoryDisplay } from '@/lib/agent-constants'
import { matchesQuery } from '../page/agent-list-model'
import type { PageAgent } from '../page/agent-page-types'
import { agentStatusOf, cannotRunIds, cannotRunReasons } from '../page/cannot-run-model'
import type { AgentStatusTone, AgentStatusView, CannotRunReason, FixPermission } from '../page/cannot-run-model'

export interface RosterEntry {
  readonly agent: PageAgent
  readonly status: AgentStatusView
  /** Why the agent cannot run, today's read first; empty when it can. */
  readonly reasons: readonly CannotRunReason[]
  readonly pinned: boolean
}

export const ROSTER_FILTERS = ['all', 'active', 'paused', 'attention'] as const
export type RosterFilter = (typeof ROSTER_FILTERS)[number]
export type RosterCounts = Readonly<Record<RosterFilter, number>>

/** The status word each pill keeps; "all" keeps every agent. */
const FILTER_TONE: Readonly<Record<Exclude<RosterFilter, 'all'>, AgentStatusTone>> = {
  active: 'active',
  paused: 'paused',
  attention: 'error',
}

/** Every agent of the list, in the list's order, with its status, reasons and pin. */
export function rosterEntries(
  agents: readonly PageAgent[],
  read: CannotRunRead | null | undefined,
  who: FixPermission,
  pinnedIds: readonly number[],
): RosterEntry[] {
  const cannotRun = cannotRunIds(agents, read)
  return agents.map((agent) => {
    const reasons = cannotRun.has(agent.id) ? cannotRunReasons(agent, read, who) : []
    return {
      agent,
      reasons,
      status: agentStatusOf(agent.status, cannotRun.has(agent.id)),
      pinned: pinnedIds.includes(agent.id),
    }
  })
}

export function matchesFilter(entry: RosterEntry, filter: RosterFilter): boolean {
  return filter === 'all' || entry.status.tone === FILTER_TONE[filter]
}

/** How many agents each pill keeps. */
export function rosterCounts(entries: readonly RosterEntry[]): RosterCounts {
  const count = (filter: RosterFilter) => entries.filter((entry) => matchesFilter(entry, filter)).length
  return { all: entries.length, active: count('active'), paused: count('paused'), attention: count('attention') }
}

/** Whether a pill is offered: Needs attention only while some agent needs it. */
export function filterOffered(filter: RosterFilter, counts: RosterCounts): boolean {
  return filter !== 'attention' || counts.attention > 0
}

/** The filter in force: a chosen Needs attention that has fallen to zero shows every agent again. */
export function effectiveFilter(filter: RosterFilter, counts: RosterCounts): RosterFilter {
  return filterOffered(filter, counts) ? filter : 'all'
}

/** The entries the Roster draws: the search (name, job title, category, capabilities) and the pill. */
export function visibleEntries(entries: readonly RosterEntry[], query: string, filter: RosterFilter): RosterEntry[] {
  return entries.filter((entry) => matchesFilter(entry, filter) && matchesQuery(entry.agent, query))
}

/** The first sentence of the first reason, without its full stop; null when the agent can run. */
export function reasonLine(entry: RosterEntry): string | null {
  const message = entry.reasons[0]?.message.trim() ?? ''
  if (!message) return null
  return message.split('. ')[0].replace(/\.$/, '')
}

/** "Finance · Accounts payable clerk", or the category alone without a job title. */
export function roleLine(agent: PageAgent): string {
  const category = getAgentCategoryDisplay(agent)
  const job = agent.job_title.trim()
  return job ? `${category} · ${job}` : category
}

/** What a screen reader hears for the card's link: the name, the status, the reason and the pin. */
export function cardLabel(entry: RosterEntry, pinnedWord: string): string {
  const reason = reasonLine(entry)
  return [entry.agent.name, entry.status.word, reason, entry.pinned ? pinnedWord : null].filter(Boolean).join(', ')
}

type StoredNumbers = Readonly<Record<string, unknown>>

/** One of the record's stored sets of numbers, or an empty one. */
function numbersOf(agent: PageAgent, field: 'performance_metrics' | 'model_usage_stats'): StoredNumbers {
  const value = agent.raw[field]
  return typeof value === 'object' && value !== null ? (value as StoredNumbers) : {}
}

/** The success rate as a fraction (0 to 1), or null when the agent has none. */
export function successRateOf(agent: PageAgent): number | null {
  const rate = numbersOf(agent, 'performance_metrics').success_rate
  return typeof rate === 'number' && Number.isFinite(rate) ? rate : null
}

export function tasksCompletedOf(agent: PageAgent): number {
  const tasks = numbersOf(agent, 'performance_metrics').tasks_completed
  return typeof tasks === 'number' && Number.isFinite(tasks) ? tasks : 0
}

/** A time that ends in its offset ("Z" or "+01:00"). */
const HAS_OFFSET = /(?:Z|[+-]\d{2}:?\d{2})$/i

/** A stored time in milliseconds, or null. The model's own time is stored in UTC with no offset, so it is read as UTC. */
function storedTime(value: unknown): number | null {
  if (typeof value !== 'string' || !value) return null
  const time = new Date(HAS_OFFSET.test(value) ? value : `${value}Z`).getTime()
  return Number.isNaN(time) ? null : time
}

/** When the agent last ran: its last task or its last model call, the later of the two; null when it never did. */
export function lastRunOf(agent: PageAgent): string | null {
  const times = [
    storedTime(numbersOf(agent, 'performance_metrics').last_task_at),
    storedTime(numbersOf(agent, 'model_usage_stats').last_used_at),
  ].filter((time): time is number => time !== null)
  return times.length > 0 ? new Date(Math.max(...times)).toISOString() : null
}

/** The success rate of an agent that has run; null for a rate with no work behind it. */
export function provenSuccessRateOf(agent: PageAgent): number | null {
  return lastRunOf(agent) || tasksCompletedOf(agent) > 0 ? successRateOf(agent) : null
}

/** The agent's team, or an empty string. */
export function teamOf(agent: PageAgent): string {
  return typeof agent.raw.team === 'string' ? agent.raw.team.trim() : ''
}
