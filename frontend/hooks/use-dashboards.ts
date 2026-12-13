/**
 * PRD-300 §5.10 and §5.13 (US-209) — the dashboards this caller may open, and the starting points.
 *
 * React Query over apiClient, keyed by workspace so switching workspaces clears them. Nothing is asked for while the
 * install has dashboards switched off (`workspace.dashboards`): every route answers 404 then. `dashboardKeys` is the
 * one place every dashboard hook takes its keys from.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { isLastingRefusal } from '@/lib/dashboards/requests'
import type { DashboardListItem, Starter } from '@/lib/dashboards/types'

const ROOT = 'dashboards'
const READ_RETRIES = 2
export const LIST_STALE_MS = 15_000
const STARTERS_STALE_MS = 60_000

export const dashboardKeys = {
  all: (ws: string | undefined) => [ROOT, ws] as const,
  list: (ws: string | undefined) => [ROOT, ws, 'list'] as const,
  starters: (ws: string | undefined) => [ROOT, ws, 'starters'] as const,
  one: (ws: string | undefined, id: string) => [ROOT, ws, 'one', id] as const,
  data: (ws: string | undefined, id: string) => [ROOT, ws, 'one', id, 'data'] as const,
  versions: (ws: string | undefined, id: string) => [ROOT, ws, 'one', id, 'versions'] as const,
  version: (ws: string | undefined, id: string, versionId: string) => [ROOT, ws, 'one', id, 'versions', versionId] as const,
  compare: (ws: string | undefined, id: string, against: string) => [ROOT, ws, 'one', id, 'compare', against] as const,
  draft: (ws: string | undefined) => [ROOT, ws, 'draft'] as const,
  /** A dashboard tile in the chat: its figures, by its document (`cardKeyOf`). Never the draft screens' key. */
  card: (ws: string | undefined, key: string) => [ROOT, ws, 'card', key] as const,
}

/** The workspace's id, and whether the install has dashboards on: a dashboard query runs only then. */
export function useDashboardsScope(): { readonly ws: string | undefined; readonly on: boolean } {
  const workspace = useWorkspace().workspace
  return { ws: workspace?.id, on: workspace?.dashboards === true }
}

/** Retries a read that may pass another time; a 4xx or an unreadable answer is not asked for again. */
export function retryRead(failures: number, error: unknown): boolean {
  return !isLastingRefusal(error) && failures < READ_RETRIES
}

/** The dashboards this caller may open. */
export function useDashboards() {
  const { ws, on } = useDashboardsScope()
  return useQuery<readonly DashboardListItem[]>({
    queryKey: dashboardKeys.list(ws),
    enabled: !!ws && on,
    queryFn: () => apiClient.listDashboards(),
    retry: retryRead,
    staleTime: LIST_STALE_MS,
  })
}

/** The starting points, each with whether its apps are connected. */
export function useDashboardStarters() {
  const { ws, on } = useDashboardsScope()
  return useQuery<readonly Starter[]>({
    queryKey: dashboardKeys.starters(ws),
    enabled: !!ws && on,
    queryFn: () => apiClient.getDashboardStarters(),
    retry: retryRead,
    staleTime: STARTERS_STALE_MS,
  })
}
