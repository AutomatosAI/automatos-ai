'use client'

/**
 * PRD-293 US-110, US-410 — the operator's read of the daily spend limit in force and today's spend
 * (`GET /api/kpi/daily-spend`, system admin only). It is the spend bar's own read: when it fails the section's
 * rows are unaffected and the bar says so in words.
 */
import { useQuery } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'

const DAILY_SPEND_PATH = '/api/kpi/daily-spend'

export interface DailySpend {
  /** The limit in force; null when there is none. */
  readonly limit_usd: number | null
  readonly limit_source: 'setting' | 'environment' | null
  readonly spent_today_usd: number
  readonly spend_day_started_at: string
  readonly spend_day_ends_at: string
}

export type SpendRead =
  | { readonly state: 'loading' }
  | { readonly state: 'failed' }
  | { readonly state: 'ready'; readonly spend: DailySpend }

export interface DailySpendRead {
  readonly read: SpendRead
  refetch(): Promise<unknown>
}

export function useDailySpend(): DailySpendRead {
  const query = useQuery({
    queryKey: ['settings', 'limits', 'daily-spend'],
    queryFn: () => apiClient.request<DailySpend>(DAILY_SPEND_PATH),
    refetchOnWindowFocus: false,
    retry: false,
  })
  if (query.data) return { read: { state: 'ready', spend: query.data }, refetch: query.refetch }
  const failed = query.isError && !query.isFetching
  return { read: { state: failed ? 'failed' : 'loading' }, refetch: query.refetch }
}
