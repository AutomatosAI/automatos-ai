/**
 * The document figures of the Analytics page (PRD-315 3.3). They are the documents people added: what agents wrote
 * is a Deliverable, counted apart, so the page never calls its figure plain "Documents". Library counts them all.
 *
 * The totals come from `GET /api/documents/analytics`, which counts in the database. The list of documents stops
 * at one read, so it fills the table and nothing else. The table sorts what it has read by any of its columns (the
 * route has no order but newest first), so a workspace with more is read one more batch at a time, on request
 * (PRD-315 6.3).
 */
import { useMemo } from 'react'
import { useInfiniteQuery, useQuery } from '@tanstack/react-query'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { withoutRepeats } from '@/lib/without-repeats'
import { readParts } from './read-parts'
import { periodFor, unifiedAnalyticsKeys } from './shared'

const FRESH_FOR_MS = 60_000
const BYTES_PER_MB = 1024 * 1024
/** The most one read of the documents list may hold. */
const LISTED_DOCUMENTS = 1000

function listedDocumentsPath(skip: number): string {
  return `/api/documents/?exclude_source_type=agent_output&limit=${LISTED_DOCUMENTS}${skip > 0 ? `&skip=${skip}` : ''}`
}

export const DOCUMENTS_LABEL = 'Documents you added'

export interface DocumentTotals {
  readonly total_documents?: number
  readonly total_storage_bytes?: number
  readonly total_storage_mb?: number
  readonly agent_outputs?: number
}

export interface DocumentFigures {
  readonly total: number
  readonly storageBytes: number
  readonly storageMb: number
  readonly agentOutputs: number
}

export function readDocumentTotals(): Promise<DocumentTotals> {
  return apiClient.request<DocumentTotals>('/api/documents/analytics')
}

export function documentFigures(totals: DocumentTotals | null): DocumentFigures {
  const storageBytes = totals?.total_storage_bytes ?? 0
  return {
    total: totals?.total_documents ?? 0,
    storageBytes,
    storageMb: totals?.total_storage_mb ?? storageBytes / BYTES_PER_MB,
    agentOutputs: totals?.agent_outputs ?? 0,
  }
}

/** What the figure leaves out: "Not counting 12 agent outputs"; nothing when agents wrote none. */
export function notCounting(agentOutputs: number): string | undefined {
  if (agentOutputs === 0) return undefined
  return `Not counting ${agentOutputs.toLocaleString()} agent output${agentOutputs === 1 ? '' : 's'}`
}

interface DocumentAnswerRow {
  readonly id: number
  readonly filename?: string | null
  readonly file_type?: string | null
  readonly file_size?: number | null
  readonly upload_date?: string | null
  readonly last_accessed?: string | null
  readonly rag_query_count?: number | null
  readonly status?: string
  readonly tags?: string[] | null
}

interface SearchTerm {
  readonly query?: string
  readonly term?: string
  readonly count?: number
  readonly frequency?: number
}

interface DocumentUsage {
  readonly total_events?: number
  readonly event_counts?: { readonly rag_query?: number; readonly document_searched?: number }
  readonly popular_search_terms?: SearchTerm[]
}

function documentRow(document: DocumentAnswerRow) {
  return {
    id: document.id,
    name: document.filename ?? '',
    type: document.file_type || 'unknown',
    size: document.file_size ?? 0,
    uploaded: document.upload_date ?? null,
    lastAccessed: document.last_accessed ?? null,
    ragQueries: document.rag_query_count ?? 0,
    status: document.status,
    tags: document.tags ?? [],
  }
}

export type AnalyticsDocument = ReturnType<typeof documentRow>

/** One batch of the documents people added, newest first, from the `skip`th on. */
async function readDocumentRows(skip: number): Promise<AnalyticsDocument[]> {
  const answer = await apiClient.request<DocumentAnswerRow[]>(listedDocumentsPath(skip))
  return Array.isArray(answer) ? answer.map(documentRow) : []
}

export interface MoreDocuments {
  /** The batch the tab read, and every one asked for since, each document once. */
  readonly documents: readonly AnalyticsDocument[]
  /** The server holds documents not read yet. */
  readonly hasMore: boolean
  readonly busy: boolean
  readonly readMore: () => void
}

/**
 * The table's documents past the first batch. Nothing is read until it is asked for. `total` is the server's count,
 * which settles whether a full batch was the last one; left out when it could not be read.
 */
export function useMoreDocuments(first: readonly AnalyticsDocument[], total?: number): MoreDocuments {
  const more = useInfiniteQuery({
    queryKey: unifiedAnalyticsKeys.moreDocuments(),
    enabled: false,
    queryFn: ({ pageParam = LISTED_DOCUMENTS }) => readDocumentRows(Number(pageParam)),
    getNextPageParam: (last, batches) => (last.length === LISTED_DOCUMENTS ? (batches.length + 1) * LISTED_DOCUMENTS : undefined),
  })
  const documents = useMemo(() => withoutRepeats([...first, ...(more.data?.pages.flat() ?? [])]), [first, more.data])
  const lastBatchWasFull = more.data === undefined ? first.length === LISTED_DOCUMENTS : Boolean(more.hasNextPage)
  return {
    documents,
    hasMore: lastBatchWasFull && (total === undefined || documents.length < total),
    busy: more.isFetching,
    readMore: () => {
      void more.fetchNextPage().then((answer) => {
        if (answer.isError) toast.error('Could not read more documents')
      })
    },
  }
}

/** The Documents tab: the totals, the latest documents as rows, and the period's searches. */
export function useDocumentAnalyticsUnified(days: number = 30) {
  return useQuery({
    queryKey: unifiedAnalyticsKeys.documents(days),
    queryFn: async () => {
      const { data, failed, someFailed } = await readParts({
        totals: readDocumentTotals,
        documents: () => readDocumentRows(0),
        usage: () => apiClient.request<DocumentUsage>(`/api/documents/analytics/usage?period=${periodFor(days)}`),
      })
      const documents = data.documents ?? []
      const events = data.usage?.event_counts
      return {
        failed,
        someFailed,
        figures: documentFigures(data.totals),
        documents,
        ragQueries: (events?.rag_query ?? 0) + (events?.document_searched ?? 0),
        usage: data.usage,
        neverAccessed: documents.filter((document) => !document.lastAccessed).length,
      }
    },
    staleTime: FRESH_FOR_MS,
  })
}
