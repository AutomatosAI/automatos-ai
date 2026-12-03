/**
 * PRD-290 §4.2 — the agent list's search and order, as pure functions.
 *
 * Search matches, as the person types, the agent's name, job title, category and capabilities (its assigned
 * tools, the apps its card shows as logos, its skills and its plugins, by name), ignoring case and the spaces
 * around the query. The order: agents that need
 * attention (cannot run, for either read) first, then A to Z by name.
 */
import { getAgentCategoryDisplay } from '@/lib/agent-constants'
import { agentStatusOf } from './cannot-run-model'
import type { AgentStatusView } from './cannot-run-model'
import type { PageAgent } from './agent-page-types'

export interface AgentListRow {
  readonly agent: PageAgent
  readonly status: AgentStatusView
  readonly needsAttention: boolean
  readonly pinned: boolean
}

export interface ListInputs {
  readonly query: string
  readonly cannotRun: ReadonlySet<number>
  readonly pinnedIds: readonly number[]
}

/** The words an agent is found by. */
export function searchWordsOf(agent: PageAgent): readonly string[] {
  const capabilities = [
    ...agent.tools.map((tool) => tool.name),
    ...agent.skills.map((skill) => skill.name),
    ...agent.plugins.map((plugin) => (typeof plugin.name === 'string' ? plugin.name : '')),
  ]
  return [agent.name, agent.job_title, getAgentCategoryDisplay(agent), ...capabilities].filter(Boolean)
}

/** Whether the agent matches the query; an empty query matches every agent. */
export function matchesQuery(agent: PageAgent, query: string): boolean {
  const needle = query.trim().toLowerCase()
  if (!needle) return true
  return searchWordsOf(agent).some((word) => word.toLowerCase().includes(needle))
}

const byName = (a: PageAgent, b: PageAgent) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' })

/** Agents that need attention first, then A to Z; a new list, the input unchanged. */
export function sortForList(agents: readonly PageAgent[], cannotRun: ReadonlySet<number>): PageAgent[] {
  const attention = agents.filter((agent) => cannotRun.has(agent.id)).sort(byName)
  const rest = agents.filter((agent) => !cannotRun.has(agent.id)).sort(byName)
  return [...attention, ...rest]
}

/** The rows the list draws, searched and ordered. */
export function listRows(agents: readonly PageAgent[], { query, cannotRun, pinnedIds }: ListInputs): AgentListRow[] {
  return sortForList(agents.filter((agent) => matchesQuery(agent, query)), cannotRun).map((agent) => {
    const needsAttention = cannotRun.has(agent.id)
    return { agent, needsAttention, status: agentStatusOf(agent.status, needsAttention), pinned: pinnedIds.includes(agent.id) }
  })
}
