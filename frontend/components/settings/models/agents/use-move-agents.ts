'use client'

/**
 * PRD-287 US-403 and US-405 — moving agents to a model that runs: `POST /api/models/agents/move` with the
 * agents' ids and where to (`default`: "Move them too" after a key; `fix`: one agent's fix on Settings → Models).
 * The server moves each through the ordinary checked save and names any it could not move, with why.
 *
 * After a move, and after any key is saved or tested, every read that shows an agent's model is read again
 * (`refreshAgentReads`): the catalogue (the popup, the closed fields, Settings → Models), the agents that cannot
 * run, the agents' own queries (`['agents', …]`, `['agent-model-config', …]`), and Auto's model (the default
 * model card), which a key can move (US-402).
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import type { QueryClient } from '@tanstack/react-query'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { agentQueryKeys } from '@/hooks/use-agent-api'
import { apiClient } from '@/lib/api-client'
import { ORCHESTRATOR_KEY } from '../use-default-model'
import { CANNOT_RUN_KEY, MOVE_AGENTS_PATH } from './agent-move-types'
import type { MoveAnswer, MoveTarget } from './agent-move-types'

/** The agent model save's own query key prefix (`hooks/use-model-api.ts`). */
export const AGENT_MODEL_CONFIG_KEY = ['agent-model-config'] as const

export interface MoveRequest {
  agentIds: readonly number[]
  to: MoveTarget
}

export function moveAgents({ agentIds, to }: MoveRequest): Promise<MoveAnswer> {
  return apiClient.post<MoveAnswer>(MOVE_AGENTS_PATH, { agent_ids: [...agentIds], to })
}

export function refreshAgentReads(queryClient: QueryClient): void {
  void queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
  void queryClient.invalidateQueries({ queryKey: [...CANNOT_RUN_KEY] })
  void queryClient.invalidateQueries({ queryKey: [...agentQueryKeys.agents] })
  void queryClient.invalidateQueries({ queryKey: [...AGENT_MODEL_CONFIG_KEY] })
  void queryClient.invalidateQueries({ queryKey: [...ORCHESTRATOR_KEY] })
}

export function useMoveAgents() {
  const queryClient = useQueryClient()
  return useMutation<MoveAnswer, Error, MoveRequest>({
    mutationFn: moveAgents,
    onSettled: () => refreshAgentReads(queryClient),
  })
}
