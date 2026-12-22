/**
 * PRD-300 §5.10 (US-209, US-217) — a dashboard's history, one version with its document, and two versions side by
 * side. A manager's reads; keyed by workspace and dashboard, so a write's invalidation of the dashboard refreshes
 * them too (./use-dashboard-edit.ts).
 */
import { useQuery } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import type { DashboardComparison, VersionDetail, VersionRow } from '@/lib/dashboards/types'
import { dashboardKeys, retryRead, useDashboardsScope } from './use-dashboards'

export type CompareDashboardAgainst = 'previous' | 'waiting'

/** Every version, newest first. */
export function useDashboardVersions(id: string) {
  const { ws, on } = useDashboardsScope()
  return useQuery<readonly VersionRow[]>({
    queryKey: dashboardKeys.versions(ws, id),
    enabled: !!ws && on && id !== '',
    queryFn: () => apiClient.listDashboardVersions(id),
    retry: retryRead,
  })
}

/** One version and its document; an empty `versionId` asks for nothing. */
export function useDashboardVersion(id: string, versionId: string) {
  const { ws, on } = useDashboardsScope()
  return useQuery<VersionDetail>({
    queryKey: dashboardKeys.version(ws, id, versionId),
    enabled: !!ws && on && id !== '' && versionId !== '',
    queryFn: () => apiClient.getDashboardVersion(id, versionId),
    retry: retryRead,
  })
}

/** The version shown now beside the one shown before, or beside the one that waits; `null` asks for nothing. */
export function useDashboardCompare(id: string, against: CompareDashboardAgainst | null) {
  const { ws, on } = useDashboardsScope()
  const side = against ?? 'previous'
  return useQuery<DashboardComparison>({
    queryKey: dashboardKeys.compare(ws, id, side),
    enabled: !!ws && on && id !== '' && against !== null,
    queryFn: () => apiClient.compareDashboard(id, side),
    retry: false,
  })
}
