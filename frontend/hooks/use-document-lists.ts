/**
 * PRD-315 3.3 — the documents, counted and paged by the server. `useDocuments` loads one page of them (100), so a
 * figure counted from it is a part: every total a person reads comes from `useDocumentTotals`, and a list that can be
 * longer than its page is read with `useDocumentPages`.
 */
import { useCallback } from 'react'
import { useInfiniteQuery, useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import type { BackendDocument } from '@/components/documents/sections/types'
import { apiClient } from '@/lib/api-client'
import { withoutRepeats } from '@/lib/without-repeats'
import { documentQueryKeys } from './use-document-api'

const STALE_MS = 30_000
const RETRIES = 2

/** Every document the list holds for a team (or for all of them), whatever has been loaded. */
export interface DocumentTotals {
  readonly total: number
  readonly chunks: number
  /** How many documents are in each status, by the status as the server writes it. */
  readonly statuses: Readonly<Record<string, number>>
}

interface DocumentPagesQuery {
  /** The team whose documents are listed (public ones and its own), or null for all teams. */
  readonly team: string | null
  /** Only documents in one of these statuses; left out for every document. */
  readonly statuses?: readonly string[]
  /** False: only what is kept in Automatos storage; true: only what a cloud drive's sync brought; left out: both. */
  readonly synced?: boolean
  readonly pageSize: number
  /** How many the list holds in all, once the server has counted. */
  readonly total?: number
  /** The first page, where the page on screen has loaded it already (`useDocuments`). An old one shows and is read again. */
  readonly firstPage?: readonly BackendDocument[]
}

export interface DocumentPages {
  readonly documents: BackendDocument[]
  readonly loading: boolean
  /** Why nothing could be read; null while there is something to show. */
  readonly error: unknown
  readonly hasMore: boolean
  readonly loadingMore: boolean
  readonly showMore: () => Promise<void>
  readonly retry: () => void
}

/** All under `documents`, which an upload, a delete and a team change invalidate. */
const documentListKeys = {
  totals: ['documents', 'totals'],
  pages: ['documents', 'pages'],
  queue: ['documents', 'queue'],
} as const

/** The address of one page of the list, or of its counts. */
function withQuery(path: string, values: Readonly<Record<string, string | number | boolean | null | undefined>>): string {
  const query = new URLSearchParams()
  for (const [name, value] of Object.entries(values)) {
    if (value !== null && value !== undefined && value !== '') query.set(name, String(value))
  }
  const text = query.toString()
  return text ? `${path}?${text}` : path
}

/** How many documents there are, counted by the server for the team filter on screen, and for `synced` as the list takes it. */
export function useDocumentTotals(team: string | null, synced?: boolean) {
  return useQuery({
    queryKey: [...documentListKeys.totals, team, synced ?? null],
    queryFn: async () => {
      const counts = await apiClient.request<{ scope: DocumentTotals }>(withQuery('/api/documents/team-counts', { team, synced }))
      return counts.scope
    },
    retry: RETRIES,
    staleTime: STALE_MS,
  })
}

/** The documents, newest first, a page at a time. `showMore` brings the next page and tells the person if it fails. */
export function useDocumentPages({ team, statuses, synced, pageSize, total, firstPage }: DocumentPagesQuery): DocumentPages {
  const queryClient = useQueryClient()
  const status = statuses?.join(',')
  const query = useInfiniteQuery({
    queryKey: [...documentListKeys.pages, team, status ?? null, synced ?? null, pageSize],
    queryFn: ({ pageParam = 0 }) =>
      apiClient.request<BackendDocument[]>(withQuery('/api/documents/', { team, status, synced, skip: Number(pageParam), limit: pageSize })),
    getNextPageParam: (last, pages) => (last.length === pageSize ? pages.length * pageSize : undefined),
    initialData: firstPage === undefined ? undefined : { pages: [[...firstPage]], pageParams: [undefined] },
    initialDataUpdatedAt: () => queryClient.getQueryState([...documentQueryKeys.documents, team])?.dataUpdatedAt,
    keepPreviousData: true,
    retry: RETRIES,
    staleTime: STALE_MS,
  })
  const documents = withoutRepeats(query.data?.pages.flat() ?? [])
  return {
    documents,
    loading: query.isLoading,
    error: documents.length === 0 ? query.error : null,
    // A full last page may be the end of the list: the server's total settles it.
    hasMore: Boolean(query.hasNextPage) && (total === undefined || documents.length < total),
    loadingMore: query.isFetchingNextPage,
    showMore: async () => {
      const next = await query.fetchNextPage()
      if (next.isError) toast.error('Could not load more documents')
    },
    retry: () => void query.refetch(),
  }
}

/** Reads the counts, the open pages and the live queue again. */
export function useRefreshDocumentLists(): () => Promise<void> {
  const queryClient = useQueryClient()
  return useCallback(async () => {
    await Promise.all(Object.values(documentListKeys).map((queryKey) => queryClient.invalidateQueries({ queryKey })))
  }, [queryClient])
}
