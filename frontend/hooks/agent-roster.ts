/**
 * The workspace's agents, all of them, as `GET /api/agents/` answers them: one request for almost every workspace, and
 * page after page for one with more agents than an answer holds. The agent hooks (use-agent-api.ts) and Analytics
 * (unified-analytics/roster.ts) both read them here.
 */
import { apiClient } from '@/lib/api-client'

/** The first part of every agent query's key: invalidating it reaches the list, each agent and what Analytics read. */
export const AGENTS_KEY = ['agents'] as const

/** The most `GET /api/agents/` answers at once (its `limit` is at most 1,000). */
export const AGENTS_PER_REQUEST = 1000

export interface AgentRosterOptions {
  /** Include the workspace's system agents (e.g. Auto). */
  readonly includeWorkspaceSystem?: boolean
}

/** Every agent of the workspace, in the server's order. Throws if a page is not a list or could not be read. */
export async function fetchAllAgents(options: AgentRosterOptions = {}): Promise<any[]> {
  let agents: any[] = []
  for (;;) {
    const page: unknown = await apiClient.getAgents(agents.length, AGENTS_PER_REQUEST, options)
    if (!Array.isArray(page)) throw new Error('Unexpected answer from the agent list')
    agents = [...agents, ...page]
    if (page.length < AGENTS_PER_REQUEST) return agents
  }
}
