'use client'

/**
 * PRD-287 §4.4 — the catalogue for the popup: one purpose, the search term and the filters, sixty
 * models at a time and more on request. Everything narrows on the server.
 */
import { useMemo } from 'react'
import { useInfiniteQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { CATALOG_PAGE_SIZE, MODEL_CATALOG_KEY, fetchCatalogPage, nextOffset } from './catalog-query'
import type { CatalogAnswer, CatalogFilters, CatalogModel, ModelPurpose, ProviderGroupInfo } from './model-types'

const CATALOG_STALE_MS = 60 * 1000

export interface ModelCatalogOptions {
  purpose: ModelPurpose
  /** The search term as sent (already debounced). */
  search: string
  filters: CatalogFilters
  includeNoTools: boolean
  /** False while the popup is closed: nothing is read. */
  enabled: boolean
}

export interface ModelCatalog {
  models: readonly CatalogModel[]
  /** Every chat provider as this workspace can call it; null under the install lock. */
  groups: readonly ProviderGroupInfo[] | null
  /** How many models match, over every page. */
  total: number
  /** The install lock is on (the answer has no providers block). */
  locked: boolean
  /** The workspace is limited to its chosen models: the server already lists only the list. */
  limited: boolean
  loading: boolean
  failed: boolean
  hasMore: boolean
  loadingMore: boolean
  loadMore: () => void
  retry: () => void
}

/** Every loaded row once: a model added between two pages shifts the offsets and can bring a row back. */
function loadedModels(pages: readonly CatalogAnswer[] | undefined): CatalogModel[] {
  const rows = (pages ?? []).flatMap((page) => page.models)
  return rows.filter((row, index) => rows.findIndex((other) => other.id === row.id) === index)
}

export function useModelCatalog({ purpose, search, filters, includeNoTools, enabled }: ModelCatalogOptions): ModelCatalog {
  const { workspace } = useWorkspace()
  const query = useInfiniteQuery<CatalogAnswer>({
    queryKey: [...MODEL_CATALOG_KEY, workspace?.id ?? null, 'browse', purpose, search, filters, includeNoTools],
    queryFn: ({ pageParam = 0 }) => fetchCatalogPage({
      purpose, search, filters, includeNoTools, offset: pageParam as number, limit: CATALOG_PAGE_SIZE,
    }),
    getNextPageParam: (_last, pages) => nextOffset(pages),
    enabled,
    staleTime: CATALOG_STALE_MS,
    retry: false,
    refetchOnWindowFocus: false,
  })
  const pages = query.data?.pages
  const models = useMemo(() => loadedModels(pages), [pages])
  const first = pages?.[0]
  return {
    models,
    groups: first?.provider_groups ?? null,
    total: first?.total ?? 0,
    locked: first !== undefined && !first.provider_groups,
    limited: first?.limited === true,
    loading: query.isLoading && enabled,
    failed: query.isError,
    hasMore: Boolean(query.hasNextPage),
    loadingMore: query.isFetchingNextPage,
    loadMore: () => void query.fetchNextPage(),
    retry: () => void query.refetch(),
  }
}
