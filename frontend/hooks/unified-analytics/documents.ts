/**
 * The document figures of the Analytics page (PRD-315 3.3). They are the documents people added: what agents wrote
 * is a Deliverable, counted apart, so the page never calls its figure plain "Documents". Library counts them all.
 *
 * The totals come from `GET /api/documents/analytics`, which counts in the database. The list of documents stops
 * at one page, so it fills the table and nothing else.
 */
import { useQuery } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { readParts } from './read-parts'
import { periodFor, unifiedAnalyticsKeys } from './shared'

const FRESH_FOR_MS = 60_000
const BYTES_PER_MB = 1024 * 1024
/** The most one page of the documents list may hold. */
const LISTED_DOCUMENTS = 1000
const LISTED_DOCUMENTS_PATH = `/api/documents/?exclude_source_type=agent_output&limit=${LISTED_DOCUMENTS}`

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

/** The Documents tab: the totals, the latest documents as rows, and the period's searches. */
export function useDocumentAnalyticsUnified(days: number = 30) {
  return useQuery({
    queryKey: unifiedAnalyticsKeys.documents(days),
    queryFn: async () => {
      const { data, failed, someFailed } = await readParts({
        totals: readDocumentTotals,
        documents: () => apiClient.request<DocumentAnswerRow[]>(LISTED_DOCUMENTS_PATH),
        usage: () => apiClient.request<DocumentUsage>(`/api/documents/analytics/usage?period=${periodFor(days)}`),
      })
      const documents = (Array.isArray(data.documents) ? data.documents : []).map(documentRow)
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
