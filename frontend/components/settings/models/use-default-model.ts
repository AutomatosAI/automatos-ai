'use client'

/**
 * PRD-287 §4.5, section 3 and D23 — the workspace's default model is the model Auto runs on. There is no
 * separate setting: this reads and saves the same route Auto's settings do, `GET`/`PUT
 * /api/workspaces/current/orchestrator`, whose `llm` block is the Auto row's model.
 *
 * "Follows this install's default" is not sent by the read: the server keeps it as a marker on the Auto row
 * (`core/llm/auto_model_sync`), and a save of the install's default pair keeps the row following it
 * (`workspace_saved_model_config`). So the tab compares the row's pair with the install's default
 * (`GET /api/models/platform-default`), and Reset saves that pair: the same thing Auto's settings' reset does.
 * A save sends only the pair, so Auto's other settings stay as they are.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { apiClient } from '@/lib/api-client'
import { canonicalProvider } from '@/lib/api/model-policy'
import { fetchPlatformDefaultRoute } from '@/lib/llm-defaults'
import type { ModelRoute } from '@/lib/llm-defaults'
import { DEFAULT_RESET, DEFAULT_SAVED } from './models-copy'

export const ORCHESTRATOR_PATH = '/api/workspaces/current/orchestrator'
export const ORCHESTRATOR_KEY = ['orchestrator-config'] as const
export const PLATFORM_DEFAULT_KEY = ['platform-default-route'] as const

/** As much of the orchestrator read as this tab uses. */
export interface OrchestratorLlmRead {
  llm?: { provider?: string | null; model_id?: string | null } | null
}

/** True when the two routes name the same model on the same provider. */
export function sameRoute(stored: ModelRoute | null, installDefault: ModelRoute | null): boolean {
  if (!stored?.model_id || !installDefault?.model_id) return false
  return stored.model_id === installDefault.model_id && canonicalProvider(stored.provider) === canonicalProvider(installDefault.provider)
}

function storedRoute(read: OrchestratorLlmRead | undefined): ModelRoute | null {
  const llm = read?.llm
  return llm?.model_id ? { provider: llm.provider ?? '', model_id: llm.model_id } : null
}

interface SaveRequest {
  route: ModelRoute
  reset: boolean
}

export function useDefaultModel() {
  const queryClient = useQueryClient()
  const config = useQuery<OrchestratorLlmRead>({
    queryKey: ORCHESTRATOR_KEY,
    queryFn: () => apiClient.get<OrchestratorLlmRead>(ORCHESTRATOR_PATH),
    retry: false,
  })
  const install = useQuery<ModelRoute>({ queryKey: PLATFORM_DEFAULT_KEY, queryFn: fetchPlatformDefaultRoute, staleTime: 60 * 1000 })
  const save = useMutation<unknown, Error, SaveRequest>({
    mutationFn: ({ route }) => apiClient.put(ORCHESTRATOR_PATH, { llm: { provider: route.provider, model_id: route.model_id } }),
    onSuccess: (_answer, { reset }) => toast.success(reset ? DEFAULT_RESET : DEFAULT_SAVED),
    // The server's own sentence: a model this workspace cannot call, or one Auto's seat refuses.
    onError: (error) => toast.error(error.message),
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: [...ORCHESTRATOR_KEY] })
      void queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    },
  })
  const route = storedRoute(config.data)
  const installDefault = install.data?.model_id ? install.data : null
  return {
    route,
    installDefault,
    follows: sameRoute(route, installDefault),
    loading: config.isLoading,
    failed: config.isError,
    retry: () => void config.refetch(),
    save,
  }
}
