'use client'

/**
 * PRD-287 §4.5 item 5 — the owner's limit: its read, and the writes as plain requests.
 *
 * Every confirmed change refreshes the limit's read and every read that depends on it
 * (`refreshAgentReads`: the catalogue, the agents that cannot run, the agents' own queries and Auto's
 * model), so the popup, the closed fields, "All models" and the cannot-run rows follow the list at once.
 * A preview changes nothing on the server, so it refreshes nothing.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import type { ModelRoute } from '@/components/models/model-types'
import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { refreshAgentReads } from '../agents/use-move-agents'
import { LIMIT_PATH, LIMIT_REMOVE_PATH, LIMIT_SWITCH_PATH, MODEL_LIMIT_KEY } from './limit-types'
import type { LimitChange, LimitRead } from './limit-types'

/** Confirm, and whether to move the agents that would stop to the workspace's default. */
export interface ConfirmOptions {
  confirm: boolean
  move_agents: boolean
}

export const PREVIEW_ONLY: ConfirmOptions = { confirm: false, move_agents: false }

export function switchLimit(limited: boolean, options: ConfirmOptions): Promise<LimitChange> {
  return apiClient.put<LimitChange>(LIMIT_SWITCH_PATH, { limited, ...options })
}

export function removeFromLimit(models: readonly ModelRoute[], options: ConfirmOptions): Promise<LimitChange> {
  return apiClient.post<LimitChange>(LIMIT_REMOVE_PATH, { models: models.map(routeBody), ...options })
}

export function addToLimit(models: readonly ModelRoute[]): Promise<LimitRead> {
  return apiClient.post<LimitRead>(LIMIT_PATH, { models: models.map(routeBody) })
}

/** Only the two fields the route accepts (it forbids any other). */
function routeBody(route: ModelRoute): ModelRoute {
  return { provider: route.provider, model_id: route.model_id }
}

export interface ModelLimit {
  read: LimitRead | null
  loading: boolean
  failed: boolean
  retry: () => void
  /** After a change: read the limit, and what depends on it, again. */
  refresh: () => void
}

/** Asked once the workspace is known, or known not to come: asked before, it would be asked again when it does. */
export function useModelLimit(): ModelLimit {
  const { workspace, isLoading: workspaceLoading } = useWorkspace()
  const queryClient = useQueryClient()
  const query = useQuery<LimitRead>({
    queryKey: [...MODEL_LIMIT_KEY, workspace?.id ?? null],
    queryFn: () => apiClient.get<LimitRead>(LIMIT_PATH),
    enabled: workspace !== null || !workspaceLoading,
    retry: false,
    refetchOnWindowFocus: false,
  })
  const refresh = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: [...MODEL_LIMIT_KEY] })
    refreshAgentReads(queryClient)
  }, [queryClient])
  return {
    read: query.data ?? null,
    loading: query.isLoading,
    failed: query.isError,
    retry: () => void query.refetch(),
    refresh,
  }
}
