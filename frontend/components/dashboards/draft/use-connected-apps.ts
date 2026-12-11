'use client'

/**
 * PRD-300 §5.13 (US-211) — the apps the workspace has connected, for the line under the description box and the
 * "Tell Auto" bar's example chips. They come from `GET /api/dashboards/sources` (`apiClient.getDashboardSources`),
 * the route that already answers a manager what a dashboard can read, connected apps included; only each app's key
 * and name are kept. Keyed by workspace with the other dashboard keys, and asked for only while dashboards are on. A
 * manager's screen only: the route is theirs. Both hooks share one query: the names are read from it.
 */
import { useQuery } from '@tanstack/react-query'

import { dashboardKeys, retryRead, useDashboardsScope } from '@/hooks/use-dashboards'
import { apiClient } from '@/lib/api-client'

import type { ConnectedApp } from './example-chips'

const SOURCES = 'sources'
const SOURCES_STALE_MS = 60_000

function namesOf(apps: readonly ConnectedApp[]): readonly string[] {
  return apps.map((app) => app.label)
}

function allOf(apps: readonly ConnectedApp[]): readonly ConnectedApp[] {
  return apps
}

function useSourcesQuery<T>(select: (apps: readonly ConnectedApp[]) => T) {
  const { ws, on } = useDashboardsScope()
  return useQuery<readonly ConnectedApp[], unknown, T>({
    queryKey: [...dashboardKeys.all(ws), SOURCES],
    enabled: !!ws && on,
    queryFn: async () => (await apiClient.getDashboardSources()).apps.map((app) => ({ app: app.app, label: app.label || app.app })),
    select,
    retry: retryRead,
    staleTime: SOURCES_STALE_MS,
  })
}

/** The connected apps' names, in the server's order. */
export function useConnectedApps() {
  return useSourcesQuery(namesOf)
}

/** The connected apps, each with its key and name, in the server's order. */
export function useConnectedSources() {
  return useSourcesQuery(allOf)
}
