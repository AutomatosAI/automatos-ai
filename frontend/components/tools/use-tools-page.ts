'use client'

/**
 * PRD-286 Wave 2 — the state of Tools & Integrations: the one search box, the sort, the category
 * and the view, the three lists the page draws, and which popup is open.
 *
 * The search runs twice: on the server for the catalogue (debounced), and in the browser over Your
 * apps and Needs connecting, which are already loaded.
 */
import { useCallback, useMemo, useState } from 'react'

import { useDebouncedValue } from '@/components/workspace/gallery-view/use-debounced-value'
import { useToolCategories, useToolsCatalogue, useWorkspaceApps } from '@/hooks/use-tools-api'
import { useViewMode } from '@/hooks/use-view-mode'
import type { ViewMode } from '@/hooks/use-view-mode'
import {
  catalogueAppView,
  connectedAppView,
  matchesSearch,
  needsConnectingView,
  sameApp,
  sortApps,
} from './app-view'
import type { AppView, SortKey } from './app-view'

const SEARCH_DEBOUNCE_MS = 400

export interface CategoryOption {
  readonly id: string
  readonly name: string
  readonly count: number
}

export interface ToolsControls {
  readonly search: string
  readonly setSearch: (value: string) => void
  readonly serverSearch: string
  readonly sortBy: SortKey
  readonly setSortBy: (value: SortKey) => void
  readonly category: string | null
  readonly setCategory: (value: string | null) => void
  readonly viewMode: ViewMode
  readonly setViewMode: (mode: ViewMode) => void
}

export function useToolsControls(): ToolsControls {
  const [search, setSearch] = useState('')
  const [sortBy, setSortBy] = useState<SortKey>('name')
  const [category, setCategory] = useState<string | null>(null)
  const [viewMode, setViewMode] = useViewMode('tools')
  const serverSearch = useDebouncedValue(search.trim(), SEARCH_DEBOUNCE_MS)
  return { search, setSearch, serverSearch, sortBy, setSortBy, category, setCategory, viewMode, setViewMode }
}

export interface AppLists {
  /** Your apps, filtered by the search and sorted. */
  readonly connected: readonly AppView[]
  /** Needs connecting, filtered by the search. */
  readonly needed: readonly AppView[]
  /** All apps: the catalogue pages loaded so far, in the server's order, without the apps under
   * Needs connecting (the server leaves out only the connected ones). */
  readonly catalogue: readonly AppView[]
  readonly catalogueTotal: number | undefined
  readonly categories: readonly CategoryOption[]
  readonly workspaceLoading: boolean
  readonly workspaceError: boolean
  readonly retryWorkspace: () => void
  readonly catalogueLoading: boolean
  readonly catalogueError: boolean
  readonly retryCatalogue: () => void
  readonly catalogueFetching: boolean
  readonly hasMore: boolean
  readonly loadMore: () => void
  /** Finds an app the page has loaded, by its name: connected first. */
  readonly find: (name: string) => AppView | undefined
}

/** The category pills: the top 15 by count, as `apiClient.getToolCategories` already cuts them. */
function categoryOptions(data: readonly Partial<CategoryOption>[] | undefined): CategoryOption[] {
  return (data ?? [])
    .filter((c) => typeof c?.name === 'string' && c.name !== '')
    .map((c) => ({ id: c.id || c.name || '', name: c.name || '', count: typeof c.count === 'number' ? c.count : 0 }))
}

function useWorkspaceLists(search: string, sortBy: SortKey) {
  const { data, isLoading, isError, refetch } = useWorkspaceApps()
  const allConnected = useMemo(() => (data?.apps ?? []).map(connectedAppView), [data])
  const allNeeded = useMemo(() => (data?.needs_connecting ?? []).map(needsConnectingView), [data])
  const connected = useMemo(
    () => sortApps(allConnected.filter((app) => matchesSearch(app, search)), sortBy),
    [allConnected, search, sortBy],
  )
  const needed = useMemo(() => allNeeded.filter((app) => matchesSearch(app, search)), [allNeeded, search])
  const retry = useCallback(() => { void refetch() }, [refetch])
  return { allConnected, allNeeded, connected, needed, isLoading, isError, retry }
}

function useCatalogueList(serverSearch: string, category: string | null) {
  const query = useToolsCatalogue({ search: serverSearch, category })
  const pages = query.data?.pages
  const catalogue = useMemo(() => (pages ?? []).flatMap((page) => page.apps.map(catalogueAppView)), [pages])
  const { hasNextPage, isFetchingNextPage, fetchNextPage, refetch } = query
  const loadMore = useCallback(() => {
    if (hasNextPage && !isFetchingNextPage) void fetchNextPage()
  }, [hasNextPage, isFetchingNextPage, fetchNextPage])
  const retryCatalogue = useCallback(() => { void refetch() }, [refetch])
  return {
    catalogue,
    catalogueTotal: pages?.[0]?.total_apps,
    catalogueLoading: query.isLoading,
    catalogueError: query.isError,
    retryCatalogue,
    catalogueFetching: query.isFetching,
    hasMore: !!hasNextPage,
    loadMore,
  }
}

/** The catalogue without the apps already drawn under Needs connecting: an app is shown once. */
export function withoutNeeded(catalogue: readonly AppView[], needed: readonly AppView[]): readonly AppView[] {
  if (needed.length === 0) return catalogue
  const neededNames = new Set(needed.map((app) => app.name.toUpperCase()))
  return catalogue.filter((app) => !neededNames.has(app.name.toUpperCase()))
}

export function useAppLists(controls: ToolsControls): AppLists {
  const workspace = useWorkspaceLists(controls.search, controls.sortBy)
  const catalogue = useCatalogueList(controls.serverSearch, controls.category)
  const { data: categoriesData } = useToolCategories()
  const categories = useMemo(() => categoryOptions(categoriesData), [categoriesData])
  const { allConnected, allNeeded } = workspace
  const loaded = catalogue.catalogue
  const shown = useMemo(() => withoutNeeded(loaded, allNeeded), [loaded, allNeeded])
  const find = useCallback(
    (name: string) => [...allConnected, ...allNeeded, ...loaded].find((app) => sameApp(app.name, name)),
    [allConnected, allNeeded, loaded],
  )
  return {
    connected: workspace.connected,
    needed: workspace.needed,
    workspaceLoading: workspace.isLoading,
    workspaceError: workspace.isError,
    retryWorkspace: workspace.retry,
    categories,
    find,
    ...catalogue,
    catalogue: shown,
  }
}

export interface AppDialogs {
  /** The app whose details popup is open. */
  readonly details: AppView | null
  readonly openDetails: (app: AppView) => void
  readonly closeDetails: () => void
  /** The app whose Disconnect confirmation is open. */
  readonly disconnecting: AppView | null
  /** Swaps the details popup for the Disconnect confirmation: one dialog at a time. */
  readonly askDisconnect: (app: AppView) => void
  readonly closeDisconnect: () => void
}

export function useAppDialogs(): AppDialogs {
  const [details, setDetails] = useState<AppView | null>(null)
  const [disconnecting, setDisconnecting] = useState<AppView | null>(null)
  const askDisconnect = useCallback((app: AppView) => {
    setDetails(null)
    setDisconnecting(app)
  }, [])
  return {
    details,
    openDetails: setDetails,
    closeDetails: useCallback(() => setDetails(null), []),
    disconnecting,
    askDisconnect,
    closeDisconnect: useCallback(() => setDisconnecting(null), []),
  }
}
