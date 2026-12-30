/**
 * Tools API Hooks
 * ==============
 *
 * React Query hooks for the Tools/Integrations UI.
 * Uses the rewrite `/api/tools/*` endpoints (DB-backed cache + connections).
 */
import { useQuery, useMutation, useQueryClient, useInfiniteQuery } from '@tanstack/react-query'
import { useAuth } from '@/lib/auth-hooks'
import { apiClient } from '@/lib/api-client'
import { useWorkspace } from '@/hooks/use-workspace'
import type { CatalogueApp, CataloguePage, ConnectedApp, NeedsConnectingApp, WorkspaceAppsAnswer } from '@/lib/tools/app-types'
import { toast } from 'sonner'

function shouldRetry(error: any) {
  const msg = String(error?.message || '')
  // Avoid retry storms when auth isn't ready / token missing.
  if (msg.includes('HTTP 401')) return false
  return true
}

/** PRD-286 W2: the workspace's apps (`GET /api/tools/connected`), one cache for the Tools page and onboarding. */
export const WORKSPACE_APPS_KEY = ['tools', 'connected'] as const
/** PRD-286 W2: the catalogue's pages on the Tools page; under `['tools']`, so every tools refresh reaches it. */
export const CATALOGUE_KEY = ['tools', 'catalogue'] as const
/** The catalogue loads this many apps at a time. */
export const CATALOGUE_PAGE_SIZE = 60
/** The most `GET /api/tools/marketplace` answers at once (its `limit` is at most 1,000). */
export const CATALOGUE_MAX_PAGE_SIZE = 1000
const WORKSPACE_APPS_STALE_MS = 30 * 1000
const CATALOGUE_STALE_MS = 5 * 60 * 1000
const TOOLS_STATS_KEY = ['tools', 'stats'] as const
const CATEGORIES_SHOWN = 15
const CATEGORIES_STALE_MS = 10 * 60 * 1000

function listOf<T>(value: unknown): T[] {
  return Array.isArray(value) ? (value as T[]) : []
}

function namedApps<T extends { app_name?: unknown }>(value: unknown): T[] {
  return listOf<T>(value).filter((app) => typeof app?.app_name === 'string' && app.app_name !== '')
}

/** `GET /api/tools/connected`, its lists defaulted and every entry without an app name dropped. */
export async function fetchWorkspaceApps(): Promise<WorkspaceAppsAnswer> {
  const answer = await apiClient.get<Partial<WorkspaceAppsAnswer> | null>('/api/tools/connected')
  const apps = namedApps<ConnectedApp>(answer?.apps)
  return {
    apps,
    total: typeof answer?.total === 'number' ? answer.total : apps.length,
    needs_connecting: namedApps<NeedsConnectingApp>(answer?.needs_connecting),
  }
}

/** The connected apps and the apps agents need that are not connected (PRD-286 §4.2). */
export function useWorkspaceApps(opts?: { enabled?: boolean }) {
  const { isLoaded, isSignedIn } = useAuth()
  return useQuery({
    queryKey: WORKSPACE_APPS_KEY,
    queryFn: fetchWorkspaceApps,
    staleTime: WORKSPACE_APPS_STALE_MS,
    enabled: (opts?.enabled ?? true) && isLoaded && isSignedIn,
    retry: (failureCount, error) => shouldRetry(error) && failureCount < 1,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
}

/** What the catalogue is asked for: the search and the category, both run on the server. */
export interface CatalogueQuery {
  readonly search: string
  readonly category: string | null
}

/** One page of the catalogue without the workspace's connected apps, most actions first (the server's order). */
export function cataloguePath({ search, category }: CatalogueQuery, offset: number, limit = CATALOGUE_PAGE_SIZE): string {
  const query = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
    exclude_connected: 'true',
  })
  if (search) query.set('search', search)
  if (category) query.set('category', category)
  return `/api/tools/marketplace?${query}`
}

export async function fetchCataloguePage(query: CatalogueQuery, offset: number, limit = CATALOGUE_PAGE_SIZE): Promise<CataloguePage> {
  const answer = await apiClient.get<Partial<CataloguePage> | null>(cataloguePath(query, offset, limit))
  const apps = namedApps<CatalogueApp>(answer?.apps)
  return {
    apps,
    total_apps: typeof answer?.total_apps === 'number' ? answer.total_apps : apps.length,
    last_synced: answer?.last_synced ?? null,
  }
}

/** The next page's offset, or undefined once a page came back short or everything is loaded. */
export function nextCatalogueOffset(last: CataloguePage, pages: readonly CataloguePage[]): number | undefined {
  const loaded = pages.reduce((sum, page) => sum + page.apps.length, 0)
  return last.apps.length === CATALOGUE_PAGE_SIZE && loaded < last.total_apps ? loaded : undefined
}

/** The catalogue, 60 apps at a time; the page asks for the next 60 on Show more. */
export function useToolsCatalogue(query: CatalogueQuery) {
  const { isLoaded, isSignedIn } = useAuth()
  return useInfiniteQuery({
    queryKey: [...CATALOGUE_KEY, query.search, query.category],
    queryFn: ({ pageParam }) => fetchCataloguePage(query, typeof pageParam === 'number' ? pageParam : 0),
    getNextPageParam: (last: CataloguePage, pages: CataloguePage[]) => nextCatalogueOffset(last, pages),
    keepPreviousData: true,
    staleTime: CATALOGUE_STALE_MS,
    enabled: isLoaded && isSignedIn,
    retry: (failureCount, error) => shouldRetry(error) && failureCount < 1,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
}

/** `GET /api/tools/stats`: the catalogue's size, its last sync, and how many apps each category holds. */
interface ToolsStatsAnswer {
  readonly total_apps?: number
  readonly last_synced?: string | null
  readonly categories?: Readonly<Record<string, number>> | null
}

export interface ToolsStats {
  readonly total_tools: number
  readonly last_synced: string | null
}

export interface ToolCategory {
  readonly id: string
  readonly name: string
  readonly count: number
}

function statsOf(answer: ToolsStatsAnswer | null): ToolsStats {
  return { total_tools: answer?.total_apps ?? 0, last_synced: answer?.last_synced ?? null }
}

/** The categories with the most apps, largest first. The catalogue has hundreds: search still finds every app. */
function categoriesOf(answer: ToolsStatsAnswer | null): ToolCategory[] {
  return Object.entries(answer?.categories ?? {})
    .map(([name, count]) => ({ id: name, name, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, CATEGORIES_SHOWN)
}

/** One read for everything taken from the stats: hooks that ask together share it, each with its own `select`. */
function useToolsStatsAnswer<T>(select: (answer: ToolsStatsAnswer | null) => T, options: { readonly staleTime?: number } = {}) {
  const { isLoaded, isSignedIn } = useAuth()
  return useQuery({
    queryKey: TOOLS_STATS_KEY,
    queryFn: () => apiClient.get<ToolsStatsAnswer | null>('/api/tools/stats'),
    select,
    ...options,
    // Avoid polling storms; rely on manual refresh + invalidations.
    refetchInterval: false,
    enabled: isLoaded && isSignedIn,
    retry: (failureCount, error) => shouldRetry(error) && failureCount < 1,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
}

/** The catalogue's size and when it was last synced. */
export function useToolsStats() {
  return useToolsStatsAnswer(statsOf)
}

/** The category pills of the catalogue. */
export function useToolCategories() {
  return useToolsStatsAnswer(categoriesOf, { staleTime: CATEGORIES_STALE_MS })
}

export type ToolsSyncResult = Awaited<ReturnType<typeof apiClient.syncToolsCache>>

export const SYNC_ALREADY_RUNNING_TITLE = 'A catalogue sync is already running.'
export const SYNC_FAILED_TITLE = 'Sync failed'
export const SYNC_FAILED_FALLBACK = 'The catalogue sync did not complete. The backend log has the details.'
export const SYNC_DONE_TITLE = 'App catalogue synced'
export const SYNC_DONE_MESSAGE = 'The app catalogue on Tools & Integrations is up to date. Refreshing the apps on this page…'

/**
 * The sync route answers 200 with the job, so a sync that failed (Composio rejected
 * the key, say) or one already running must not read as "finished".
 */
function announceSyncResult(result: ToolsSyncResult) {
  if (result?.already_running) {
    toast(SYNC_ALREADY_RUNNING_TITLE, { description: 'This Sync did not start another one. Refresh the page when it is done.' })
  } else if (result?.status === 'failed') {
    toast.error(SYNC_FAILED_TITLE, { description: result.error || SYNC_FAILED_FALLBACK })
  } else {
    toast(SYNC_DONE_TITLE, { description: SYNC_DONE_MESSAGE })
  }
}

export interface ComposioSyncedConnection {
  readonly app_name: string
  readonly alias?: string
  readonly scope_tier?: string
  readonly connection_id?: string
}

export interface ComposioSyncResult {
  readonly synced_count?: number
  readonly synced?: readonly ComposioSyncedConnection[]
  readonly connections?: readonly unknown[]
  readonly skipped?: number
  readonly total_active?: number
}

export function syncedCountOf(result: ComposioSyncResult | null | undefined): number {
  if (!result) return 0
  if (typeof result.synced_count === 'number') return result.synced_count
  if (Array.isArray(result.synced)) return result.synced.length
  return 0
}

export async function syncComposioConnections(): Promise<ComposioSyncResult> {
  return apiClient.post<ComposioSyncResult>('/api/composio/connections/sync')
}

export function useSyncComposioConnections() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: syncComposioConnections,
    onSuccess: (result) => {
      queryClient.invalidateQueries({ queryKey: WORKSPACE_APPS_KEY })
      queryClient.invalidateQueries({ queryKey: ['tools'] })
      const count = syncedCountOf(result)
      const label = count === 1 ? '1 connection synced from Composio.' : `${count} connections synced from Composio.`
      toast(count > 0 ? 'Composio connections synced' : 'Composio connections up to date', {
        description: label,
      })
    },
    onError: (error: unknown) => {
      const description = error instanceof Error ? error.message : 'Failed to sync connections from Composio.'
      toast.error('Composio sync failed', { description })
    },
  })
}

export function useSyncToolsCache() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: (syncType: 'full' | 'incremental' = 'full') => apiClient.syncToolsCache(syncType),
    onSuccess: (result) => {
      queryClient.invalidateQueries({ queryKey: ['tools'] })
      announceSyncResult(result)
    },
    onError: (error: any) => {
      toast.error(SYNC_FAILED_TITLE, { description: error.message || 'Failed to sync tools cache.' })
    },
  })
}

export type IntegrationsStatus = Awaited<ReturnType<typeof apiClient.getIntegrationsStatus>>

/**
 * PRD-233 S2 — can Composio integrations run on this server? Drives the
 * "integrations disabled" card on the Tools page; `available` is the same
 * predicate the backend tool router uses, so the UI never claims more than
 * the agents can actually reach.
 *
 * The workspace is in the key so that a switch leaves no answer to act on until the new one lands: the custom
 * connectors wait for `partner_tools_enabled`, and would otherwise be read once with the old answer and once again.
 */
export function useIntegrationsStatus() {
  const { isLoaded, isSignedIn } = useAuth()
  const { workspaceId, loading } = useWorkspace()
  return useQuery({
    queryKey: ['tools', 'integrations-status', workspaceId],
    queryFn: () => apiClient.getIntegrationsStatus(),
    staleTime: 5 * 60 * 1000, // 5 minutes — flips only on a backend restart
    enabled: isLoaded && isSignedIn && !loading,
    retry: (failureCount, error) => shouldRetry(error) && failureCount < 1,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
}
