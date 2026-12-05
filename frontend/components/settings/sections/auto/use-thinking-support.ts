'use client'

/**
 * PRD-293 US-205, US-404 — whether Auto's model takes a thinking level, for the dial. It asks the catalogue's
 * list about the model shown (an unsaved pick included), on its provider, once per model and again on Retry; the
 * answer is judged by the server's own rule (`thinkingSupport`, the catalogue's `takes_thinking_level`).
 *
 * `no-model` with no read while no model is chosen; `unknown` while the read is out; `failed` when it failed.
 * The dial is open only on `supported`.
 */
import { useQuery } from '@tanstack/react-query'

import { CURRENT_LOOKUP_LIMIT, fetchCatalogPage } from '@/components/models/catalog-query'
import { NO_FILTERS } from '@/components/models/model-types'
import type { CatalogAnswer } from '@/components/models/model-types'
import { currentFrom } from '@/components/models/use-current-model'
import type { ThinkingSupport } from '@/components/settings/orchestrator-settings-config'

export interface ThinkingSupportState {
  readonly support: ThinkingSupport
  /** Reads the catalogue again, after a failed read. */
  retry(): void
}

/**
 * The dial's state for one catalogue answer about Auto's model: supported only when the answer says the server
 * sends a level to it (`takes_thinking_level`, the rule the call follows); unsupported when it says otherwise or
 * does not list the model; unknown when the answer proves neither (a partial page, no answer, no model).
 */
export function thinkingSupport(answer: CatalogAnswer | null | undefined, modelId: string): ThinkingSupport {
  if (!modelId || !answer || !Array.isArray(answer.models)) return 'unknown'
  const current = currentFrom(answer, modelId)
  if (current.status === 'found') return current.model.takes_thinking_level === true ? 'supported' : 'unsupported'
  return current.status === 'missing' ? 'unsupported' : 'unknown'
}

interface ShownModel {
  readonly provider: string
  readonly modelId: string
}

export function useThinkingSupport({ provider, modelId }: ShownModel): ThinkingSupportState {
  const model = modelId.trim()
  const servedBy = provider.trim() || null
  const query = useQuery({
    queryKey: ['settings', 'auto', 'thinking', servedBy, model],
    queryFn: async () => thinkingSupport(await fetchCatalogPage({
      purpose: 'list', search: model, filters: NO_FILTERS, includeNoTools: true, provider: servedBy,
      offset: 0, limit: CURRENT_LOOKUP_LIMIT,
    }), model),
    enabled: model !== '',
    retry: false,
    refetchOnWindowFocus: false,
  })
  const failed = query.isError && !query.isFetching
  const support: ThinkingSupport = model === '' ? 'no-model' : failed ? 'failed' : query.data ?? 'unknown'
  return { support, retry: () => { void query.refetch() } }
}
