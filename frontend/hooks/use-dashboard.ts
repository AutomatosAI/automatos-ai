/**
 * PRD-300 §5.8 (US-209, US-212) — one dashboard as this caller sees it, and its latest figures.
 *
 * `useDashboard` reads `GET /api/dashboards/{id}`: the record, the shown version's message with its feeds' states,
 * and what the caller may do. `useDashboardData` re-reads `GET …/data` every minute while the page is open and the
 * tab is visible, and streams live datasource telemetry feeds via authenticated SSE (`useDashboardStream`).
 * Multi-feed SSE bursts are merged into a full `/feeds` `updateDataModel` snapshot preserving sibling tool/automatos/
 * module feeds so React render batching never drops sibling tile updates. A dashboard with neither kind of source is
 * never asked for again on its own: its figures are the ones each read brings.
 */
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useRef } from 'react'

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
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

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

/** Merge an incoming SSE `updateDataModel` frame into the accumulated feeds map safely. */
export function mergeStreamFeeds(base: FeedStates, message: DataMessage): FeedStates {
  const { path, value } = message.updateDataModel
  if (path === '/feeds') {
    const parsed = parseFeedStates(value)
    return parsed === null ? base : Object.freeze({ ...base, ...parsed })
  }
  if (path.startsWith('/feeds/')) {
    const key = path.slice('/feeds/'.length)
    if (!key || key.includes('/') || FORBIDDEN_KEYS.has(key)) return base
    const parsed = parseFeedState(value)
    if (parsed !== null) {
      return Object.freeze({ ...base, [key]: parsed })
    }
  }
  return base
}

const SCHEDULED_KINDS: ReadonlySet<string> = new Set(['tool', 'datasource'])

/**
 * When the figures were last refreshed: the latest `fetched_at` of the tool and datasource feeds, as the server
 * works out `refreshed_at` (`feed_states.refreshed_at`), so a stream's snapshot of stored figures never marks them
 * as refreshed now. `null` when none has been fetched.
 */
export function refreshedAtOf(feeds: FeedStates): string | null {
  let latest: string | null = null
  for (const state of Object.values(feeds)) {
    const at = state.fetched_at
    if (at === null || !SCHEDULED_KINDS.has(state.source.kind) || Number.isNaN(Date.parse(at))) continue
    if (latest === null || Date.parse(at) > Date.parse(latest)) latest = at
  }
  return latest
}

/** Build a merged `/feeds` `DataMessage` so batched React updates never drop sibling tiles in a burst. */
export function mergedDataMessage(surfaceId: string, feeds: FeedStates): DataMessage {
  return Object.freeze({
    version: '1.0',
    updateDataModel: Object.freeze({
      surfaceId,
      path: '/feeds',
      value: feeds as Readonly<Record<string, unknown>>,
    }),
  })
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
  // Nothing but the read brings this dashboard's figures.
  const readOnly = !hasTools && !hasLive
  const versionTag = answer ? `${answer.dashboard.updated_at}:${shown?.createSurface.surfaceId ?? ''}` : ''
  const lastVersionRef = useRef<string>(versionTag)

  useEffect(() => {
    if (!answer || (!readOnly && versionTag === lastVersionRef.current)) return
    lastVersionRef.current = versionTag
    const fresh = dataOfAnswer(answer)
    if (fresh !== undefined) {
      queryClient.setQueryData<DashboardData>(dashboardKeys.data(ws, id), fresh)
    }
  }, [answer, id, queryClient, readOnly, versionTag, ws])

  const handleStreamUpdate = useCallback(
    (message: DataMessage) => {
      queryClient.setQueryData<DashboardData>(dashboardKeys.data(ws, id), (prev) => {
        const baseFeeds = prev?.feeds ?? answer?.feeds ?? {}
        const nextFeeds = mergeStreamFeeds(baseFeeds, message)
        if (nextFeeds === baseFeeds && prev !== undefined) return prev
        const surfaceId = shown?.createSurface.surfaceId ?? message.updateDataModel.surfaceId
        return {
          messages: [mergedDataMessage(surfaceId, nextFeeds)],
          refreshed_at: refreshedAtOf(nextFeeds),
          feeds: nextFeeds,
        }
      })
    },
    [answer?.feeds, id, queryClient, shown?.createSurface.surfaceId, ws],
  )

  const stream = useDashboardStream(id, !!ws && on && id !== '' && hasLive, handleStreamUpdate, ws)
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
