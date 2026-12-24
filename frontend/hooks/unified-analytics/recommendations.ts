import { useQuery, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { formatMoney, formatUnitPrice } from '@/lib/analytics-figures'
import { readParts } from './read-parts'
import { readRoster } from './roster'
import { unifiedAnalyticsKeys } from './shared'

const FRESH_FOR_MS = 5 * 60_000
const SHOWN = 5
const NAMED_AGENTS = 3
const TYPE_ORDER: Readonly<Record<Recommendation['type'], number>> = { cost: 0, performance: 1, document: 2, quota: 3 }

export interface Recommendation {
  readonly id: string
  readonly type: 'cost' | 'performance' | 'document' | 'quota'
  readonly title: string
  readonly description: string
  readonly impact: string
}

interface ServerRecommendation {
  readonly type: string
  readonly title: string
  readonly description: string
  readonly affected_agent_ids?: number[]
  readonly potential_savings?: number | null
}

interface AgentRow {
  readonly id: number
  readonly name: string
  readonly status?: string
  readonly skills?: readonly unknown[] | null
  readonly tools?: readonly unknown[] | null
}

interface SpendSummary {
  readonly total_cost?: number
  readonly total_tokens?: number
  readonly total_requests?: number
}

function withoutAny(list: readonly unknown[] | null | undefined): boolean {
  return !list || list.length === 0
}

function namesOf(agents: readonly AgentRow[]): string {
  return agents.map((agent) => agent.name).slice(0, NAMED_AGENTS).join(', ')
}

/** The server's own suggestions, each agent by its name and each saving to the cent. */
function serverSuggestions(recommendations: readonly ServerRecommendation[], agents: readonly AgentRow[]): Recommendation[] {
  return recommendations.flatMap((rec, index) => {
    if (rec.type === 'info') return [] // the server's "no suggestions" placeholder
    const id = rec.affected_agent_ids?.[0]
    const name = id === undefined ? undefined : agents.find((agent) => agent.id === id)?.name
    const named = (text: string) => (name ? text.replace(`Agent ${id}`, name) : text)
    return [{
      id: `llm-${index}`,
      type: 'cost' as const,
      title: named(rec.title),
      description: named(rec.description),
      impact: rec.potential_savings ? `Potential savings: ${formatMoney(rec.potential_savings)}/month` : 'Cost optimization',
    }]
  })
}

function agentSuggestions(agents: readonly AgentRow[]): Recommendation[] {
  const active = agents.filter((agent) => agent.status === 'active')
  const noSkills = active.filter((agent) => withoutAny(agent.skills))
  const noTools = active.filter((agent) => withoutAny(agent.tools))
  const more = noSkills.length > NAMED_AGENTS ? ` and ${noSkills.length - NAMED_AGENTS} more` : ''
  return [
    ...(noSkills.length > 0 ? [{
      id: 'no-skills',
      type: 'performance' as const,
      title: `${noSkills.length} active agent${noSkills.length > 1 ? 's have' : ' has'} no skills assigned`,
      description: `${namesOf(noSkills)}${more}. Assign skills to improve routing accuracy.`,
      impact: 'Better agent routing',
    }] : []),
    ...(noTools.length > 0 && noTools.length < agents.length ? [{
      id: 'no-tools',
      type: 'performance' as const,
      title: `${noTools.length} agent${noTools.length > 1 ? 's have' : ' has'} no connected tools`,
      description: `${namesOf(noTools)}. Connect Composio tools so agents can take real actions.`,
      impact: 'Enable tool usage',
    }] : []),
  ]
}

/** What the last 30 days cost, or how to start; nothing when the spend could not be read. */
function spendSuggestions(spend: SpendSummary | null, agents: readonly AgentRow[]): Recommendation[] {
  if (!spend) return []
  const cost = spend.total_cost ?? 0
  const requests = spend.total_requests ?? 0
  const active = agents.filter((agent) => agent.status === 'active').length
  if (cost > 0) {
    const each = formatUnitPrice(requests > 0 ? cost / requests : 0)
    const tokens = (spend.total_tokens ?? 0).toLocaleString()
    return [{
      id: 'cost-summary',
      type: 'cost',
      title: `${formatMoney(cost)} spent across ${requests.toLocaleString()} LLM requests`,
      description: `Average ${each}/request. ${tokens} tokens used across ${active} active agent${active === 1 ? '' : 's'}.`,
      impact: 'Cost overview',
    }]
  }
  if (requests > 0 || agents.length === 0) return []
  return [{
    id: 'no-usage',
    type: 'quota',
    title: 'No LLM usage tracked yet',
    description: `${agents.length} agents configured. Chat with an agent or run a Playbook to start tracking usage and costs.`,
    impact: 'Getting started',
  }]
}

export function useRecommendations() {
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: unifiedAnalyticsKeys.recommendations(),
    queryFn: async (): Promise<Recommendation[]> => {
      const { data, someFailed } = await readParts({
        suggestions: () => apiClient.request<ServerRecommendation[]>('/api/analytics/llm/recommendations'),
        agents: () => readRoster(queryClient),
        spend: () => apiClient.request<SpendSummary>('/api/analytics/llm/summary?period=30d'),
      })
      const agents: AgentRow[] = Array.isArray(data.agents) ? data.agents : []
      const suggestions = Array.isArray(data.suggestions) ? data.suggestions : []
      const found = [
        ...serverSuggestions(suggestions, agents),
        ...agentSuggestions(agents),
        ...spendSuggestions(data.spend, agents),
      ]
      // Nothing found while a read failed is not "no insights yet" (PRD-315 3.5).
      if (found.length === 0 && someFailed) throw new Error('The suggestions could not be worked out: a read failed.')
      return found.sort((a, b) => TYPE_ORDER[a.type] - TYPE_ORDER[b.type]).slice(0, SHOWN)
    },
    staleTime: FRESH_FOR_MS,
  })
}
