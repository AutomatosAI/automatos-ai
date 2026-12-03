'use client'

/**
 * PRD-287 §4.4 — the model a page holds, as the catalogue sees it now: its name, who pays, and
 * when it cannot run, why. The field reads it by name on the stored provider, with the models
 * without tool calling included, so the stored model is found whatever its facts. A model the
 * catalogue no longer lists is `missing`: retired, or outside the install lock. One outside the
 * owner's limit is found through the list read, with its reason (US-401). One whose own provider cannot be
 * called but which the fallback serves (R6, `served_by`) is found with the serving provider's label.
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
  | { status: 'found'; model: CatalogModel; group: ProviderGroupInfo | null; locked: boolean; servedByLabel: string | null }
  | { status: 'missing'; locked: boolean }

/** A provider's label as the answer gives it (its providers block, else its labels), else its slug. */
export function providerLabelIn(answer: CatalogAnswer, slug: string): string {
  const group = answer.provider_groups?.find((candidate) => candidate.provider === slug)
  return group?.label ?? answer.provider_labels?.[slug] ?? slug
}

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
  const servedByLabel = model.served_by ? providerLabelIn(answer, model.served_by) : null
  return { status: 'found', model, group, locked, servedByLabel }
}

/** A stored model the answer leaves out because the workspace is limited (not because it is retired). */
export function hiddenByLimit(answer: CatalogAnswer | undefined, modelId: string, purpose: ModelPurpose): boolean {
  if (!answer || answer.limited !== true || purpose === 'list') return false
  return currentFrom(answer, modelId).status === 'missing'
}

function lookupQuery(workspaceId: string | null, purpose: ModelPurpose, modelId: string, provider: string | null, enabled: boolean) {
  return {
    queryKey: [...MODEL_CATALOG_KEY, workspaceId, 'current', purpose, modelId, provider],
    queryFn: () => fetchCatalogPage({
      purpose, search: modelId, filters: NO_FILTERS, includeNoTools: true, provider,
      offset: 0, limit: CURRENT_LOOKUP_LIMIT,
    }),
    enabled,
    staleTime: LOOKUP_STALE_MS,
    retry: false,
    refetchOnWindowFocus: false,
  }
}

/**
 * The stored model as the catalogue sees it. Under the owner's limit the server lists only the list for
 * Auto and an agent, so a stored model off the list is absent there; it is then read once more as the
 * list read (`purpose=list`) sees it, where it is found with its reason, `outside_limit`, and the
 * server's sentence. It is never mistaken for a retired model.
 */
export function useCurrentModel(value: ModelValue, purpose: ModelPurpose): CurrentModel {
  const { workspace } = useWorkspace()
  const workspaceId = workspace?.id ?? null
  const modelId = value.model_id?.trim() ?? ''
  const provider = value.provider?.trim() || null
  const query = useQuery<CatalogAnswer>(lookupQuery(workspaceId, purpose, modelId, provider, modelId.length > 0))
  const offList = hiddenByLimit(query.data, modelId, purpose)
  const listQuery = useQuery<CatalogAnswer>(lookupQuery(workspaceId, 'list', modelId, provider, offList))
  if (!modelId) return { status: 'none' }
  const answered = offList ? listQuery : query
  if (answered.data) return currentFrom(answered.data, modelId)
  return answered.isError ? { status: 'failed' } : { status: 'loading' }
}
