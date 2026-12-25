import { useQuery } from '@tanstack/react-query'

import { cacheShare, type UsageGroup } from '@/lib/analytics-usage'
import { apiClient } from '@/lib/api-client'
import { readParts } from './read-parts'
import { periodFor, unifiedAnalyticsKeys } from './shared'

const FRESH_FOR_MS = 60_000

interface SpendSummary {
  readonly total_cost?: number
  readonly total_requests?: number
  readonly cache_read_tokens?: number
  readonly cost_trend?: ReadonlyArray<{ readonly date: string; readonly cost: number }>
}

/** What was spent, on how many requests, and how much of it the prompt cache served, from the summary and the routes. */
export function costHeadline(summary: SpendSummary | null, routes: UsageGroup[]) {
  return {
    // PRD-292 §4.7: a failed summary is null here, which would read as "no spend"; this says it failed, so a
    // reader can show a dash instead of a 0.
    summaryFailed: summary === null,
    summary: {
      totalCost: summary?.total_cost || 0,
      totalRequests: summary?.total_requests || 0,
      cacheReadTokens: summary?.cache_read_tokens || 0,
      cacheShare: cacheShare(routes),
    },
    costTrend: (summary?.cost_trend ?? []).map((day) => ({ date: day.date, total_cost: day.cost })),
  }
}

/**
 * The spend figures of the Command Center's number strip: two reads, where the LLM & Costs tab
 * (useCostAnalyticsUnified) makes six. Its key sits under the tab's own, so what makes that stale makes this stale.
 */
export function useCostHeadline(days: number) {
  return useQuery({
    queryKey: [...unifiedAnalyticsKeys.costs(days), 'headline'],
    queryFn: async () => {
      const period = periodFor(days)
      const { data } = await readParts({
        summary: () => apiClient.request<SpendSummary>(`/api/analytics/llm/summary?period=${period}`),
        routes: () => apiClient.request<UsageGroup[]>(`/api/analytics/llm/usage?period=${period}&group_by=route`),
      })
      return costHeadline(data.summary, Array.isArray(data.routes) ? data.routes : [])
    },
    staleTime: FRESH_FOR_MS,
  })
}
