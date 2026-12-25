import { useQuery, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { meteredCost, type ProviderUsage } from '@/lib/analytics-usage'
import { documentFigures, readDocumentTotals } from './documents'
import { missionFigures, type MissionStats } from './mission-numbers'
import { readParts } from './read-parts'
import { readRoster } from './roster'
import { periodFor, unifiedAnalyticsKeys } from './shared'

const FRESH_FOR_MS = 60_000

interface AgentRow {
  readonly status?: string
}
interface SpendSummary {
  readonly total_cost?: number
  readonly total_requests?: number
  readonly by_provider?: ProviderUsage[]
}
interface SpendProjection {
  readonly projected_monthly?: number
  readonly change_percent?: number | null
}

function listOf<T>(answer: unknown): T[] {
  return Array.isArray(answer) ? answer : []
}

/** The spend llm_usage booked for the period, never the per-agent totals, which ignore the selector and miss sessions. */
function spendFigures(summary: SpendSummary | null, projection: SpendProjection | null) {
  const providers = listOf<ProviderUsage>(summary?.by_provider)
  return {
    currentPeriod: summary?.total_cost ?? 0,
    projectedMonthly: projection?.projected_monthly ?? 0,
    changePercent: projection?.change_percent ?? null,
    meteredCost: meteredCost(providers),
    requests: summary?.total_requests ?? 0,
    providers,
  }
}

/** The four headline figures. `failed` names the reads that did not answer; their figures are not zeros. */
export function useAnalyticsOverview(days: number = 30) {
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: unifiedAnalyticsKeys.overview(days),
    queryFn: async () => {
      const period = periodFor(days)
      const { data, failed, someFailed } = await readParts({
        agents: () => readRoster(queryClient),
        spend: () => apiClient.request<SpendSummary>(`/api/analytics/llm/summary?period=${period}`),
        projection: () => apiClient.request<SpendProjection>(`/api/analytics/llm/projections?period=${period}`),
        documents: readDocumentTotals,
        missions: () => apiClient.request<MissionStats>(`/api/missions/stats?period=${period}`),
      })
      const agents = listOf<AgentRow>(data.agents)
      return {
        failed,
        someFailed,
        agents: { total: agents.length, active: agents.filter((agent) => agent.status === 'active').length },
        missions: missionFigures(data.missions),
        documents: documentFigures(data.documents),
        cost: spendFigures(data.spend, data.projection),
      }
    },
    staleTime: FRESH_FOR_MS,
  })
}

// ============= HEARTBEATS (PRD-55; the route is super_admin only) =============

export interface HeartbeatEvent {
  readonly source_type: string
  readonly source_id: string
  /** The agent's name, or the workspace's. */
  readonly source_name?: string | null
  readonly status: string
  readonly created_at: string
}

interface HeartbeatAnswer {
  readonly today?: { total_heartbeats?: number; total_tokens?: number; successes?: number; errors?: number }
  readonly recent_events?: HeartbeatEvent[]
}

export function useHeartbeatActivity(enabled: boolean) {
  return useQuery({
    queryKey: unifiedAnalyticsKeys.heartbeats(),
    enabled,
    queryFn: async () => {
      const answer = await apiClient.request<HeartbeatAnswer>('/api/heartbeat/analytics')
      return {
        total: answer?.today?.total_heartbeats ?? 0,
        tokens: answer?.today?.total_tokens ?? 0,
        successes: answer?.today?.successes ?? 0,
        errors: answer?.today?.errors ?? 0,
        recent: listOf<HeartbeatEvent>(answer?.recent_events),
      }
    },
    staleTime: FRESH_FOR_MS,
  })
}

// ============= CHANNELS (PRD-55) =============

interface ChannelAnswer {
  readonly today_by_source?: Record<string, number>
  readonly channels?: ReadonlyArray<{ platform?: string | null; total_messages?: number }>
}

/** Messages by channel: today's by source, and a connected channel's own total where today has none. */
export function channelMessages(answer: ChannelAnswer | null): Record<string, number> {
  const today = Object.entries(answer?.today_by_source ?? {}).reduce<Record<string, number>>(
    (counts, [source, count]) => ({ ...counts, [source.toLowerCase()]: (counts[source.toLowerCase()] ?? 0) + count }),
    {},
  )
  return (answer?.channels ?? []).reduce<Record<string, number>>((counts, channel) => {
    const name = (channel.platform ?? '').toLowerCase()
    return name && !counts[name] ? { ...counts, [name]: channel.total_messages ?? 0 } : counts
  }, today)
}

export function useChannelActivity() {
  return useQuery({
    queryKey: unifiedAnalyticsKeys.channels(),
    queryFn: async () => channelMessages(await apiClient.request<ChannelAnswer>('/api/channels/analytics')),
    staleTime: FRESH_FOR_MS,
  })
}
