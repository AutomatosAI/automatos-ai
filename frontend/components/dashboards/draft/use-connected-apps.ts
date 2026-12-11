'use client'

/**
 * PRD-300 §5.13 (US-211) — the names of the apps the workspace has connected, for the line under the description box.
 * They come from `GET /api/dashboards/sources` (`apiClient.getDashboardSources`), the route that already answers a
 * manager what a dashboard can read, connected apps included; only the apps' names are kept. Keyed by workspace with
 * the other dashboard keys, and asked for only while dashboards are on. A manager's screen only: the route is theirs.
 */
import { useQuery } from '@tanstack/react-query'

import { dashboardKeys, retryRead, useDashboardsScope } from '@/hooks/use-dashboards'
import { apiClient } from '@/lib/api-client'

const SOURCES = 'sources'
const SOURCES_STALE_MS = 60_000

/** The connected apps' names, in the server's order. */
export function useConnectedApps() {
  const { ws, on } = useDashboardsScope()
  return useQuery<readonly string[]>({
    queryKey: [...dashboardKeys.all(ws), SOURCES],
    enabled: !!ws && on,
    queryFn: async () => (await apiClient.getDashboardSources()).apps.map((app) => app.label || app.app),
    retry: retryRead,
    staleTime: SOURCES_STALE_MS,
  })
}
