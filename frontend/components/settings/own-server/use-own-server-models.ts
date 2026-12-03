'use client'

/**
 * PRD-285 §5.4: the data behind "Models on your server".
 *
 * - What the server lists: `GET …/own-server/models/available` (asks the workspace's own server).
 * - What is added: the catalogue's models on `own_server` (`GET /api/marketplace/llm/catalog?provider=own_server`,
 *   PRD-287 §4.3), which lists this workspace's own server's rows and no other workspace's. Every change
 *   refreshes the catalogue's queries (MODEL_CATALOG_KEY), so the model popup shows an added model and drops
 *   a removed one without a reload.
 */
import { useMemo } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { MODEL_CATALOG_KEY, fetchCatalogPage } from '@/components/models/catalog-query'
import { NO_FILTERS } from '@/components/models/model-types'
import type { CatalogAnswer, CatalogModel } from '@/components/models/model-types'
import { apiClient, type ApiHttpError } from '@/lib/api-client'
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

/**
 * The catalogue's largest page (`limit` ≤ 1000 on the route): more than a server's list may hold
 * (`MAX_LISTED_MODELS`, 500), so every added model is in one answer.
 */
const ADDED_MODELS_LIMIT = 1000

export const ownServerAddedKey = (workspaceId: string | null) =>
  [...MODEL_CATALOG_KEY, workspaceId, 'own-server-added'] as const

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

/** The models already added from the workspace's own server: the catalogue's rows on `own_server`. */
export function useAddedServerModels() {
  const { workspaceId } = useWorkspace()
  const { data, isLoading } = useQuery<CatalogAnswer>({
    queryKey: ownServerAddedKey(workspaceId),
    queryFn: () => fetchCatalogPage({
      purpose: 'list', search: '', filters: NO_FILTERS, includeNoTools: true, provider: OWN_SERVER_PROVIDER,
      offset: 0, limit: ADDED_MODELS_LIMIT,
    }),
    enabled: !!workspaceId,
  })
  const models = useMemo<CatalogModel[]>(
    () => (data?.models ?? []).filter((m) => m.serving_provider === OWN_SERVER_PROVIDER),
    [data],
  )
  return { models, isLoading }
}

/** Add, change and remove a model. Each refusal reaches the caller with the backend's `detail` as its message. */
export function useOwnServerModelMutations() {
  const queryClient = useQueryClient()
  const { workspaceId } = useWorkspace()
  const refresh = () => {
    queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    queryClient.invalidateQueries({ queryKey: [...ownServerAvailableKey(workspaceId)] })
    queryClient.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
  }

  const add = useMutation<CatalogModel, ApiHttpError, OwnServerModelCreate>({
    mutationFn: (body) => apiClient.post<CatalogModel>(OWN_SERVER_MODELS_PATH, body),
    onSuccess: refresh,
  })

  const update = useMutation<CatalogModel, ApiHttpError, { id: number; changes: OwnServerModelChanges }>({
    mutationFn: ({ id, changes }) => apiClient.patch<CatalogModel>(`${OWN_SERVER_MODELS_PATH}/${id}`, changes),
    onSuccess: refresh,
  })

  const remove = useMutation<unknown, ApiHttpError, number>({
    mutationFn: (id) => apiClient.delete(`${OWN_SERVER_MODELS_PATH}/${id}`),
    onSuccess: refresh,
  })

  return { add, update, remove }
}
