'use client'

/**
 * PRD-285 §5.4: the data behind "Models on your server".
 *
 * - What the server lists: `GET …/own-server/models/available` (asks the workspace's own server).
 * - What is added: the workspace's installed models (`useWorkspaceModels`, the agent model
 *   picker's own query) whose route is `own_server`. Every change refreshes that query, so the
 *   picker shows an added model and drops a removed one without a reload.
 */
import { useMemo } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiClient, type ApiHttpError } from '@/lib/api-client'
import { useWorkspaceModels, type ModelInfo } from '@/hooks/use-model-api'
import { useWorkspace } from '@/hooks/use-workspace'
import { WHERE_CALLS_GO_KEY } from '../use-where-calls-go'
import {
  OWN_SERVER_AVAILABLE_PATH,
  OWN_SERVER_MODELS_PATH,
  OWN_SERVER_PROVIDER,
  type AvailableServerModels,
  type OwnServerModelChanges,
  type OwnServerModelCreate,
} from './own-server-types'

/** The server's list is per workspace (each has its own server), so its cache key carries the workspace id. */
export const ownServerAvailableKey = (workspaceId: string | null) =>
  ['own-server-models-available', workspaceId] as const

/** The installed-model queries an add, a change or a remove makes stale (as llm-model-card does). */
const INSTALLED_MODEL_KEYS = [['workspace-models'], ['installed-model-ids'], ['marketplaceLlmModels']] as const

/**
 * What the workspace's own server lists; a refusal is not retried. Only the open dialog's panel
 * calls this, so the server is asked only while someone is looking.
 */
export function useAvailableServerModels() {
  const { workspaceId } = useWorkspace()
  return useQuery<AvailableServerModels, ApiHttpError>({
    queryKey: ownServerAvailableKey(workspaceId),
    queryFn: () => apiClient.get<AvailableServerModels>(OWN_SERVER_AVAILABLE_PATH),
    retry: false,
    enabled: !!workspaceId,
  })
}

/** The models already added from the workspace's own server. */
export function useAddedServerModels() {
  const { data, isLoading } = useWorkspaceModels()
  const models = useMemo<ModelInfo[]>(
    () => (data ?? []).filter((m) => m.serving_provider === OWN_SERVER_PROVIDER),
    [data],
  )
  return { models, isLoading }
}

/** Add, change and remove a model. Each refusal reaches the caller with the backend's `detail` as its message. */
export function useOwnServerModelMutations() {
  const queryClient = useQueryClient()
  const { workspaceId } = useWorkspace()
  const refresh = () => {
    INSTALLED_MODEL_KEYS.forEach((queryKey) => queryClient.invalidateQueries({ queryKey: [...queryKey] }))
    queryClient.invalidateQueries({ queryKey: [...ownServerAvailableKey(workspaceId)] })
    queryClient.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
  }

  const add = useMutation<ModelInfo, ApiHttpError, OwnServerModelCreate>({
    mutationFn: (body) => apiClient.post<ModelInfo>(OWN_SERVER_MODELS_PATH, body),
    onSuccess: refresh,
  })

  const update = useMutation<ModelInfo, ApiHttpError, { id: number; changes: OwnServerModelChanges }>({
    mutationFn: ({ id, changes }) => apiClient.patch<ModelInfo>(`${OWN_SERVER_MODELS_PATH}/${id}`, changes),
    onSuccess: refresh,
  })

  const remove = useMutation<unknown, ApiHttpError, number>({
    mutationFn: (id) => apiClient.delete(`${OWN_SERVER_MODELS_PATH}/${id}`),
    onSuccess: refresh,
  })

  return { add, update, remove }
}
