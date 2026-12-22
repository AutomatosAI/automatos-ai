'use client'

import { useMemo, useState } from 'react'
import { useInfiniteQuery, useQuery, useQueryClient, type InfiniteData } from '@tanstack/react-query'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'

import type { PluginSummary } from './plugin-types'

/** The server's largest page. The tab opens on its first twenty and shows twenty more at a time. */
const PAGE_SIZE = 100
const SHOWN_STEP = 20
const PLUGINS_KEY = ['marketplace', 'plugins'] as const
/** The order the tab opens in. */
export const POPULAR_ORDER = 'popular'

interface PluginPage {
  readonly items: PluginSummary[]
  readonly total: number
}

/** A plugin waiting for an admin's approval, as the admin route lists it. */
type PendingPlugin = Pick<PluginSummary, 'id' | 'slug' | 'name' | 'version' | 'description' | 'security_status' | 'created_at'>

interface PluginsQuery {
  /** A category's slug, or null for every category. */
  readonly category: string | null
  readonly sort: string
  readonly search: string
  readonly isAdmin: boolean
}

/** The pending plugin as a card draws it: what the admin route does not say is left empty. */
function pendingSummary(plugin: PendingPlugin): PluginSummary {
  return {
    id: plugin.id, slug: plugin.slug, name: plugin.name, version: plugin.version, description: plugin.description,
    category_id: null, category_name: null, tags: [], skills_count: 0, commands_count: 0, agents_count: 0, hooks_count: 0,
    token_estimate: 0, enable_count: 0, is_featured: false, security_status: plugin.security_status, approval_status: 'pending',
    original_author: null, license: null, created_at: plugin.created_at,
  }
}

function matches(plugin: PluginSummary, query: string): boolean {
  return [plugin.name, plugin.description, plugin.slug, ...(plugin.tags || [])].some((text) => text?.toLowerCase().includes(query))
}

/** The pages with one plugin's enable count moved by one, as the server has just moved it. */
function withEnableCount(data: InfiniteData<PluginPage> | undefined, pluginId: string, by: 1 | -1) {
  if (data === undefined) return undefined
  const moved = (plugin: PluginSummary) =>
    plugin.id === pluginId ? { ...plugin, enable_count: Math.max(0, plugin.enable_count + by) } : plugin
  return { ...data, pages: data.pages.map((page) => ({ ...page, items: page.items.map(moved) })) }
}

/**
 * PRD-315 4.7: the featured plugins lead a page of the opening view (every category, most popular first), because the
 * tab has no row of its own for them. A chosen category or order is left as asked. Each page is put in order by itself,
 * so a page read later never moves a card already on screen.
 */
function featuredFirst(items: readonly PluginSummary[]): PluginSummary[] {
  return [...items.filter((plugin) => plugin.is_featured), ...items.filter((plugin) => !plugin.is_featured)]
}

/** The approved plugins, a server page at a time, once each: two pages may both hold one the order moved. */
function useApprovedPlugins({ category, sort }: Pick<PluginsQuery, 'category' | 'sort'>) {
  const queryKey = [...PLUGINS_KEY, category, sort]
  const query = useInfiniteQuery({
    queryKey,
    queryFn: ({ pageParam = 1 }) =>
      apiClient.listPlugins({ category: category ?? undefined, sort, page: Number(pageParam), limit: PAGE_SIZE }) as Promise<PluginPage>,
    getNextPageParam: (last, pages) => (pages.length * PAGE_SIZE < last.total ? pages.length + 1 : undefined),
  })
  const openingView = category === null && sort === POPULAR_ORDER
  const plugins = useMemo(() => {
    const items = query.data?.pages.flatMap((page) => (openingView ? featuredFirst(page.items) : page.items)) ?? []
    return [...new Map(items.map((plugin) => [plugin.id, plugin])).values()]
  }, [query.data, openingView])
  return { query, queryKey, plugins, total: query.data?.pages[0]?.total ?? 0 }
}

/** For an admin, the plugins waiting for approval that are not in the approved list already. */
function usePendingPlugins(isAdmin: boolean, approved: readonly PluginSummary[]): PluginSummary[] {
  const { data } = useQuery({
    queryKey: [...PLUGINS_KEY, 'pending'],
    queryFn: () => apiClient.get<{ items: PendingPlugin[] }>(`/api/admin/plugins/pending?limit=${PAGE_SIZE}`),
    enabled: isAdmin,
  })
  return useMemo(() => {
    const known = new Set(approved.map((plugin) => plugin.id))
    return (data?.items ?? []).filter((plugin) => !known.has(plugin.id)).map(pendingSummary)
  }, [data, approved])
}

/**
 * PRD-315 3.8 — the Marketplace's plugins: the approved ones by category and order, and for an admin those waiting for
 * approval after them. The tab opens on twenty; "Show more" shows twenty more, reading the server's next page when the
 * loaded ones run out. A search looks through what is loaded, and "Show more" then loads more to look through.
 */
export function useMarketplacePlugins({ category, sort, search, isAdmin }: PluginsQuery) {
  const queryClient = useQueryClient()
  const { query, queryKey, plugins, total } = useApprovedPlugins({ category, sort })
  const pending = usePendingPlugins(isAdmin, plugins)

  // How many are shown belongs to one category and order: another starts at the first twenty again.
  const view = `${category ?? ''}:${sort}`
  const [reached, setReached] = useState({ view, count: SHOWN_STEP })
  const count = reached.view === view ? reached.count : SHOWN_STEP

  const text = search.trim().toLowerCase()
  const searching = text !== ''
  const all = [...plugins, ...pending]
  const shownPlugins = plugins.slice(0, count)

  const showMore = async () => {
    if (query.hasNextPage && (searching || count + SHOWN_STEP > plugins.length)) {
      const next = await query.fetchNextPage()
      if (next.isError) {
        toast.error('Could not load more capabilities')
        return
      }
    }
    if (!searching) setReached({ view, count: count + SHOWN_STEP })
  }

  return {
    all,
    shown: searching ? all.filter((plugin) => matches(plugin, text)) : [...shownPlugins, ...pending],
    /** How many there are to choose from in this category, loaded or not. */
    available: total + pending.length,
    isLoading: query.isLoading,
    error: plugins.length === 0 ? query.error : null,
    end: {
      shown: searching ? plugins.length : shownPlugins.length,
      total,
      filtered: searching,
      hasMore: Boolean(query.hasNextPage) || (!searching && count < plugins.length),
      busy: query.isFetchingNextPage,
      onMore: () => void showMore(),
    },
    refresh: () => void queryClient.invalidateQueries({ queryKey: PLUGINS_KEY }),
    moveEnableCount: (pluginId: string, by: 1 | -1) =>
      queryClient.setQueryData<InfiniteData<PluginPage>>(queryKey, (data) => withEnableCount(data, pluginId, by)),
  }
}
