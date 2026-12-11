/**
 * PRD-300 §5.8 (US-209, US-212) — one dashboard as this caller sees it, and its latest figures.
 *
 * `useDashboard` reads `GET /api/dashboards/{id}`: the record, the shown version's message with its feeds' states,
 * and what the caller may do. `useDashboardData` re-reads `GET …/data` every minute while the page is open and the
 * tab is visible. Where the read is already cached when the figures are first asked for, they start from the figures
 * the read carries, and the timer asks a minute later.
 * It asks for nothing for a dashboard with no stored source: only a feed from a connected app is stored and refreshed
 * on a timer, and the others are read as the page opens.
 */
import { useQuery } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { hasToolFeed } from '@/lib/dashboards/document'
import { dataOfAnswer } from '@/lib/dashboards/requests'
import type { DashboardAnswer, DashboardData } from '@/lib/dashboards/types'
import { dashboardKeys, retryRead, useDashboardsScope } from './use-dashboards'

const READ_STALE_MS = 15_000
/** How often an open dashboard re-reads its figures. */
export const DATA_EVERY_MS = 60_000

/** One dashboard as this caller sees it. */
export function useDashboard(id: string) {
  const { ws, on } = useDashboardsScope()
  return useQuery<DashboardAnswer>({
    queryKey: dashboardKeys.one(ws, id),
    enabled: !!ws && on && id !== '',
    queryFn: () => apiClient.getDashboard(id),
    retry: retryRead,
    staleTime: READ_STALE_MS,
  })
}

/** The dashboard's latest figures, re-read on a timer while the page is open and visible. */
export function useDashboardData(id: string) {
  const { ws, on } = useDashboardsScope()
  const read = useDashboard(id)
  const answer = read.data
  const shown = answer?.messages[0]
  const stored = shown !== undefined && hasToolFeed(shown)
  return useQuery<DashboardData>({
    queryKey: dashboardKeys.data(ws, id),
    enabled: !!ws && on && id !== '' && stored,
    queryFn: () => apiClient.getDashboardData(id),
    initialData: answer === undefined ? undefined : dataOfAnswer(answer),
    initialDataUpdatedAt: read.dataUpdatedAt,
    staleTime: DATA_EVERY_MS,
    refetchInterval: DATA_EVERY_MS,
    refetchIntervalInBackground: false,
    retry: retryRead,
  })
}
