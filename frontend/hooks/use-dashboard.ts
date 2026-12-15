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
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { apiClient } from '@/lib/api-client'
import { hasDatasourceFeed, hasToolFeed } from '@/lib/dashboards/document'
import { parseFeedState, parseFeedStates } from '@/lib/dashboards/parse'
import { dataOfAnswer } from '@/lib/dashboards/requests'
import type { DashboardAnswer, DashboardData, DataMessage, FeedStates } from '@/lib/dashboards/types'
import { useDashboardStream } from './use-dashboard-stream'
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

function mergeStreamFeeds(base: FeedStates, message: DataMessage): FeedStates {
  const { path, value } = message.updateDataModel
  if (path === '/feeds') {
    return parseFeedStates(value) ?? base
  }
  if (path.startsWith('/feeds/')) {
    const key = path.slice('/feeds/'.length)
    const parsed = parseFeedState(value)
    if (key && parsed !== null) {
      return Object.freeze({ ...base, [key]: parsed })
    }
  }
  return base
}

/** The dashboard's latest figures, streamed via authenticated SSE for telemetry feeds or polled on a timer. */
export function useDashboardData(id: string) {
  const { ws, on } = useDashboardsScope()
  const queryClient = useQueryClient()
  const read = useDashboard(id)
  const answer = read.data
  const shown = answer?.messages[0]
  const hasTools = shown !== undefined && hasToolFeed(shown)
  const hasLive = shown !== undefined && hasDatasourceFeed(shown)

  const handleStreamUpdate = useCallback(
    (message: DataMessage) => {
      queryClient.setQueryData<DashboardData>(dashboardKeys.data(ws, id), (prev) => {
        const baseFeeds = prev?.feeds ?? answer?.feeds ?? {}
        return {
          messages: [message],
          refreshed_at: new Date().toISOString(),
          feeds: mergeStreamFeeds(baseFeeds, message),
        }
      })
    },
    [answer?.feeds, id, queryClient, ws],
  )

  const stream = useDashboardStream(id, !!ws && on && id !== '' && hasLive, handleStreamUpdate)
  const shouldPoll = hasTools || (hasLive && stream.fallbackToPolling)

  return useQuery<DashboardData>({
    queryKey: dashboardKeys.data(ws, id),
    enabled: !!ws && on && id !== '' && shouldPoll,
    queryFn: () => apiClient.getDashboardData(id),
    initialData: answer === undefined ? undefined : dataOfAnswer(answer),
    initialDataUpdatedAt: read.dataUpdatedAt,
    staleTime: DATA_EVERY_MS,
    refetchInterval: shouldPoll ? DATA_EVERY_MS : false,
    refetchIntervalInBackground: false,
    retry: retryRead,
  })
}
