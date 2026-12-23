'use client'

/**
 * PRD-309 Wave 3 — Workspace alerts query hook for `/dashboards/alerts`.
 *
 * Since the dashboards review (package 5, FE-18) it reads the list a page of `ALERTS_PAGE_SIZE` at a time, each page
 * from the offset the pages before it reached, until the server's `total` is loaded; it asks again every
 * `ALERTS_REFRESH_MS` while the page is open, so an alert that fires or clears shows without a click; and it gives
 * the server's `firing` count, which counts every firing alert of the severity asked for, not only the loaded ones.
 * A row the server moved down a page between two reads shows once (`withoutRepeats`). A failed "Load more" and a
 * failed background refresh are told apart (`moreFailed`, `refreshFailed`): each has its own message and retry, and
 * the loaded rows stay in both.
 */
import { useInfiniteQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { dashboardKeys, retryRead, useDashboardsScope } from '@/hooks/use-dashboards'
import { apiClient } from '@/lib/api-client'
import type { WorkspaceAlert, WorkspaceAlertsAnswer } from '@/lib/dashboards/types'
import { withoutRepeats } from '@/lib/without-repeats'

export type AlertStatusFilter = 'all' | 'firing' | 'resolved'
export type AlertSeverityFilter = 'all' | 'critical' | 'warning' | 'info'

/** Rows asked for at a time. */
export const ALERTS_PAGE_SIZE = 100
/** How often the open page asks the server again: the telemetry ticker's checks run every few seconds to a minute. */
export const ALERTS_REFRESH_MS = 30_000

export interface WorkspaceAlertsView {
  readonly alerts: readonly WorkspaceAlert[]
  /** The server's count of firing alerts of the severity asked for, whatever the status filter; 0 until loaded. */
  readonly firing: number
  readonly isLoading: boolean
  readonly isError: boolean
  readonly isFetching: boolean
  readonly hasMore: boolean
  readonly loadingMore: boolean
  /** The last "Load more" failed: the loaded rows stay, and `loadMore` asks for the page again. */
  readonly moreFailed: boolean
  /** A background refresh failed while rows were loaded: they stay, and `refetch` asks again. */
  readonly refreshFailed: boolean
  readonly loadMore: () => void
  readonly refetch: () => void
}

/** The offset of the next page, or `undefined` once the pages hold the server's `total`. */
export function nextAlertsOffset(last: WorkspaceAlertsAnswer, pages: readonly WorkspaceAlertsAnswer[]): number | undefined {
  const loaded = pages.reduce((sum, page) => sum + page.count, 0)
  return last.count > 0 && loaded < last.total ? loaded : undefined
}

export function useWorkspaceAlerts(
  statusFilter: AlertStatusFilter,
  severityFilter: AlertSeverityFilter,
  enabled: boolean,
): WorkspaceAlertsView {
  const { ws, on } = useDashboardsScope()
  const apiStatus = statusFilter === 'all' ? undefined : statusFilter
  const apiSeverity = severityFilter === 'all' ? undefined : severityFilter

  const query = useInfiniteQuery<WorkspaceAlertsAnswer>({
    queryKey: [...dashboardKeys.all(ws), 'workspace-alerts', statusFilter, severityFilter],
    enabled: enabled && !!ws && on,
    queryFn: ({ pageParam = 0 }) =>
      apiClient.listWorkspaceAlerts({
        ...(apiStatus ? { status: apiStatus } : {}),
        ...(apiSeverity ? { severity: apiSeverity } : {}),
        limit: ALERTS_PAGE_SIZE,
        ...(pageParam > 0 ? { offset: pageParam } : {}),
      }),
    getNextPageParam: nextAlertsOffset,
    retry: retryRead,
    staleTime: 15_000,
    refetchInterval: ALERTS_REFRESH_MS,
  })
  const [nextPageFailed, setNextPageFailed] = useState(false)
  const pages = query.data?.pages ?? []
  const failedWithRows = query.isError && pages.length > 0
  return {
    alerts: withoutRepeats(pages.flatMap((page) => page.alerts)),
    firing: pages[0]?.firing ?? 0,
    isLoading: query.isLoading,
    isError: query.isError && pages.length === 0,
    isFetching: query.isFetching,
    hasMore: Boolean(query.hasNextPage),
    loadingMore: query.isFetchingNextPage,
    moreFailed: failedWithRows && nextPageFailed,
    refreshFailed: failedWithRows && !nextPageFailed,
    loadMore: () => void query.fetchNextPage().then((result) => setNextPageFailed(result.isError)),
    refetch: () => {
      setNextPageFailed(false)
      void query.refetch()
    },
  }
}
