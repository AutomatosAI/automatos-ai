'use client'

/**
 * PRD-300, the page at rest — loads the dashboards' sub-entries into their store (./dashboard-entries-store.ts).
 *
 * Mounted once, inside WorkspaceProvider and the query client (components/providers.tsx), beside the menu's own
 * loader. It reads the list this person may open through the same query the dashboard pages use (`useDashboards`),
 * which asks nothing while the install has dashboards off. A save, a rename and a delete already put their answer in
 * that query or ask it again (hooks/use-dashboard-edit.ts), so the sub-entries follow them. A list that failed or is
 * still loading gives no sub-entries. It draws nothing.
 */
import { useEffect, useMemo } from 'react'

import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { useDashboards } from '@/hooks/use-dashboards'

import { NO_DASHBOARD_CHILDREN, dashboardChildren } from './dashboard-entries'
import { useDashboardEntriesStore } from './dashboard-entries-store'

export function DashboardEntriesLoader(): null {
  const list = useDashboards()
  const manager = useIsWorkspaceManager()
  const show = useDashboardEntriesStore((state) => state.show)
  const items = list.isError ? undefined : list.data
  const children = useMemo(() => (items === undefined ? NO_DASHBOARD_CHILDREN : dashboardChildren(items, manager)), [items, manager])
  useEffect(() => show(children), [children, show])
  return null
}
