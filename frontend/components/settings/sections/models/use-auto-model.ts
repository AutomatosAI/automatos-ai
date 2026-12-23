'use client'

/**
 * PRD-293 US-405 (PRD-287 §4.5, D23) — the workspace's default model, which is the model Auto runs on: the same
 * route Auto's settings read and save (`GET`/`PUT /api/workspaces/current/orchestrator`, its `llm` block). A pick
 * saves at once and alone, sending only the pair, so Auto's other settings stay as they are.
 *
 * "Follows this install's default" is the read's own flag (`llm.follows_install_default`). Reset saves the
 * install's default pair (`GET /api/models/platform-default`), which the server keeps following.
 *
 * Its read is the card's own: when it failed, only the card says so, with Retry.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { ORCHESTRATOR_KEY, ORCHESTRATOR_PATH, PLATFORM_DEFAULT_KEY } from '@/components/settings/models/use-default-model'
import type { OrchestratorLlmRead } from '@/components/settings/models/use-default-model'
import { apiClient } from '@/lib/api-client'
import { fetchPlatformDefaultRoute } from '@/lib/llm-defaults'
import type { ModelRoute } from '@/lib/llm-defaults'

const INSTALL_DEFAULT_STALE_MS = 60 * 1000

export interface AutoModel {
  readonly state: 'loading' | 'failed' | 'ready'
  /** The pair Auto runs on; null when none is stored. */
  readonly route: ModelRoute | null
  /** The install's default pair; null until read, or when it has none. */
  readonly installDefault: ModelRoute | null
  readonly follows: boolean
  readonly retry: () => void
  save(route: ModelRoute): Promise<void>
}

function storedRoute(read: OrchestratorLlmRead | undefined): ModelRoute | null {
  const llm = read?.llm
  return llm?.model_id ? { provider: llm.provider ?? '', model_id: llm.model_id } : null
}

export function useAutoModel(): AutoModel {
  const client = useQueryClient()
  const config = useQuery<OrchestratorLlmRead>({
    queryKey: [...ORCHESTRATOR_KEY], queryFn: () => apiClient.get<OrchestratorLlmRead>(ORCHESTRATOR_PATH), retry: false,
  })
  const install = useQuery<ModelRoute>({
    queryKey: [...PLATFORM_DEFAULT_KEY], queryFn: fetchPlatformDefaultRoute, staleTime: INSTALL_DEFAULT_STALE_MS,
  })
  const save = useCallback(async (route: ModelRoute) => {
    try {
      await apiClient.put(ORCHESTRATOR_PATH, { llm: { provider: route.provider, model_id: route.model_id } })
    } finally {
      void client.invalidateQueries({ queryKey: [...ORCHESTRATOR_KEY] })
      void client.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    }
  }, [client])
  const state = config.isError && !config.data ? 'failed' : config.data ? 'ready' : 'loading'
  return {
    state,
    route: storedRoute(config.data),
    installDefault: install.data?.model_id ? install.data : null,
    follows: Boolean(config.data?.llm?.follows_install_default),
    retry: () => { void config.refetch() },
    save,
  }
}
