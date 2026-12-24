'use client'

/**
 * PRD-287 §4.5 — Settings → Models' one catalogue read for its side column, its provider cards, the limit and
 * the model lists: one row (`limit=1`), since only the providers block, the counts and the refresh times are
 * read. Its query key starts with MODEL_CATALOG_KEY, so a saved key, a refresh or a deployment refreshes it
 * with the popup.
 */
import { useQuery } from '@tanstack/react-query'

import { MODEL_CATALOG_KEY, catalogPath } from '@/components/models/catalog-query'
import { NO_FILTERS } from '@/components/models/model-types'
import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import type { ModelsSummaryAnswer } from './models-summary'

const SUMMARY_STALE_MS = 60 * 1000

export const SUMMARY_PATH = catalogPath({
  purpose: 'list', search: '', filters: NO_FILTERS, includeNoTools: false, offset: 0, limit: 1,
})

export interface ModelsSummary {
  answer: ModelsSummaryAnswer | null
  loading: boolean
  failed: boolean
  retry: () => void
}

/** Asked once the workspace is known, or known not to come: asked before, it would be asked again when it does. */
export function useModelsSummary(): ModelsSummary {
  const { workspace, isLoading: workspaceLoading } = useWorkspace()
  const query = useQuery<ModelsSummaryAnswer>({
    queryKey: [...MODEL_CATALOG_KEY, workspace?.id ?? null, 'summary'],
    queryFn: () => apiClient.get<ModelsSummaryAnswer>(SUMMARY_PATH),
    staleTime: SUMMARY_STALE_MS,
    enabled: workspace !== null || !workspaceLoading,
    retry: false,
    refetchOnWindowFocus: false,
  })
  return {
    answer: query.data ?? null,
    loading: query.isLoading,
    failed: query.isError,
    retry: () => void query.refetch(),
  }
}
