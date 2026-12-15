'use client'

/**
 * PRD-309 Wave 3 — Workspace alerts query hook for `/dashboards/alerts`.
 */
import { useQuery } from '@tanstack/react-query'

import { dashboardKeys, retryRead, useDashboardsScope } from '@/hooks/use-dashboards'
import { apiClient } from '@/lib/api-client'

export type AlertStatusFilter = 'all' | 'firing' | 'resolved'
export type AlertSeverityFilter = 'all' | 'critical' | 'warning' | 'info'

export function useWorkspaceAlerts(statusFilter: AlertStatusFilter, severityFilter: AlertSeverityFilter, enabled: boolean) {
  const { ws, on } = useDashboardsScope()
  const apiStatus = statusFilter === 'all' ? undefined : statusFilter
  const apiSeverity = severityFilter === 'all' ? undefined : severityFilter

  return useQuery({
    queryKey: [...dashboardKeys.all(ws), 'workspace-alerts', statusFilter, severityFilter],
    enabled: enabled && !!ws && on,
    queryFn: () =>
      apiClient.listWorkspaceAlerts({
        ...(apiStatus ? { status: apiStatus } : {}),
        ...(apiSeverity ? { severity: apiSeverity } : {}),
        limit: 100,
      }),
    retry: retryRead,
    staleTime: 15_000,
  })
}
