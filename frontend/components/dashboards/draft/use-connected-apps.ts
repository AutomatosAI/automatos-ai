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
import type { DatasourceSource } from '@/lib/dashboards/types'

import type { ConnectedApp } from './example-chips'

const SOURCES = 'sources'
const SOURCES_STALE_MS = 60_000

interface ConnectedSourcesBundle {
  readonly apps: readonly ConnectedApp[]
  readonly datasources: readonly DatasourceSource[]
  readonly telemetryEnabled: boolean
}

function namesOf(bundle: ConnectedSourcesBundle): readonly string[] {
  return bundle.apps.map((app) => app.label)
}

function appsOf(bundle: ConnectedSourcesBundle): readonly ConnectedApp[] {
  return bundle.apps
}

function datasourcesOf(bundle: ConnectedSourcesBundle): readonly DatasourceSource[] {
  return bundle.datasources
}

function summaryOf(bundle: ConnectedSourcesBundle): {
  readonly names: readonly string[]
  readonly hasDatasources: boolean
  readonly telemetryEnabled: boolean
} {
  const dsLabels = bundle.datasources.map((d) => d.name_label || `${d.name} (${d.engine})`)
  return {
    names: [...bundle.apps.map((a) => a.label), ...dsLabels],
    hasDatasources: bundle.datasources.length > 0,
    telemetryEnabled: bundle.telemetryEnabled,
  }
}

function useSourcesQuery<T>(select: (bundle: ConnectedSourcesBundle) => T) {
  const { ws, on } = useDashboardsScope()
  return useQuery<ConnectedSourcesBundle, unknown, T>({
    queryKey: [...dashboardKeys.all(ws), SOURCES],
    enabled: !!ws && on,
    queryFn: async () => {
      const res = await apiClient.getDashboardSources()
      return {
        apps: (res.apps ?? []).map((app) => ({ app: app.app, label: app.label || app.app })),
        datasources: res.datasources ?? [],
        telemetryEnabled: res.telemetry_enabled !== undefined ? res.telemetry_enabled : Array.isArray(res.datasources),
      }
    },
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
  return useSourcesQuery(appsOf)
}

/** The connected telemetry datasources (Prometheus / Loki), in the server's order. */
export function useConnectedDatasources() {
  return useSourcesQuery(datasourcesOf)
}

/** Combined connected source labels (apps + telemetry datasources) for the ConnectedLine. */
export function useConnectedSourceSummary() {
  return useSourcesQuery(summaryOf)
}
