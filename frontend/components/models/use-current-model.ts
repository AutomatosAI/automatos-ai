'use client'

/**
 * PRD-287 §4.4 — the model a page holds, as the catalogue sees it now: its name, who pays, and
 * when it cannot run, why. The field reads it by name on the stored provider, with the models
 * without tool calling included, so the stored model is found whatever its facts. A model the
 * catalogue no longer lists is `missing`: retired, or outside the install lock.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { CURRENT_LOOKUP_LIMIT, MODEL_CATALOG_KEY, fetchCatalogPage } from './catalog-query'
import { NO_FILTERS } from './model-types'
import type { CatalogAnswer, CatalogModel, ModelPurpose, ModelValue, ProviderGroupInfo } from './model-types'

const LOOKUP_STALE_MS = 60 * 1000

export type CurrentModel =
  | { status: 'none' }
  | { status: 'loading' }
  | { status: 'failed' }
  | { status: 'found'; model: CatalogModel; group: ProviderGroupInfo | null; locked: boolean }
  | { status: 'missing'; locked: boolean }

/**
 * The stored model in one catalogue answer: the exact id, the provider filter having run on the
 * server. The search also matches names and descriptions, so an answer that did not hold every
 * match proves nothing: the model is `missing` only when the answer was complete.
 */
export function currentFrom(answer: CatalogAnswer, modelId: string): CurrentModel {
  const locked = !answer.provider_groups
  const model = answer.models.find((candidate) => candidate.model_id === modelId)
  if (!model && answer.total > answer.models.length) return { status: 'failed' }
  if (!model) return { status: 'missing', locked }
  const group = answer.provider_groups?.find((candidate) => candidate.provider === model.serving_provider) ?? null
  return { status: 'found', model, group, locked }
}

export function useCurrentModel(value: ModelValue, purpose: ModelPurpose): CurrentModel {
  const { workspace } = useWorkspace()
  const modelId = value.model_id?.trim() ?? ''
  const provider = value.provider?.trim() || null
  const query = useQuery<CatalogAnswer>({
    queryKey: [...MODEL_CATALOG_KEY, workspace?.id ?? null, 'current', purpose, modelId, provider],
    queryFn: () => fetchCatalogPage({
      purpose, search: modelId, filters: NO_FILTERS, includeNoTools: true, provider,
      offset: 0, limit: CURRENT_LOOKUP_LIMIT,
    }),
    enabled: modelId.length > 0,
    staleTime: LOOKUP_STALE_MS,
    retry: false,
    refetchOnWindowFocus: false,
  })
  if (!modelId) return { status: 'none' }
  if (query.data) return currentFrom(query.data, modelId)
  return query.isError ? { status: 'failed' } : { status: 'loading' }
}
