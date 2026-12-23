'use client'

/**
 * PRD-300, the page at rest — loads the dashboards' sub-entries into their store (./dashboard-entries-store.ts).
 *
 * Mounted once, inside WorkspaceProvider and the query client (components/providers.tsx), beside the menu's own
 * loader. It reads the list this person may open through the same query the dashboard pages use (`useDashboards`),
 * which asks nothing while the install has dashboards off. A save, a rename and a delete already put their answer in
 * that query or ask it again (hooks/use-dashboard-edit.ts), so the sub-entries follow them. A list that failed or is
 * still loading gives no sub-entries. It draws nothing. The Alerts entry's count is the server's `firing` count, so
 * it holds past any page size; one row is asked for (dashboards review, package 5, FE-18).
 */
import { useEffect, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'

import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { dashboardKeys, retryRead, useDashboards, useDashboardsScope } from '@/hooks/use-dashboards'
import { apiClient } from '@/lib/api-client'

import { NO_DASHBOARD_CHILDREN, dashboardChildren } from './dashboard-entries'
import { useDashboardEntriesStore } from './dashboard-entries-store'

const ALERTS_STALE_MS = 30_000

export function DashboardEntriesLoader(): null {
  const list = useDashboards()
  const manager = useIsWorkspaceManager()
  const { ws, on } = useDashboardsScope()
  const canQueryAlerts = manager && !!ws && on && typeof apiClient.listWorkspaceAlerts === 'function'
  const firingAlerts = useQuery({
    queryKey: [...dashboardKeys.all(ws), 'alerts-firing-count'],
    enabled: canQueryAlerts,
    queryFn: () => apiClient.listWorkspaceAlerts({ status: 'firing', limit: 1 }),
    retry: retryRead,
    staleTime: ALERTS_STALE_MS,
  })
  const show = useDashboardEntriesStore((state) => state.show)
  const items = list.isError ? undefined : list.data
  const alertsEnabled = canQueryAlerts && firingAlerts.data !== undefined
  const firingAlertCount = firingAlerts.data?.firing ?? 0
  const children = useMemo(
    () => (items === undefined ? NO_DASHBOARD_CHILDREN : dashboardChildren(items, manager, { alertsEnabled, firingAlertCount })),
    [items, manager, alertsEnabled, firingAlertCount],
  )
  useEffect(() => show(children), [children, show])
  return null
}
