'use client'

/**
 * PRD-287 §4.7 (US-405) — the agents of this workspace that cannot run, and those that run through a
 * fallback: `GET /api/models/agents/cannot-run` (any member who may read agents). Worked out by the server
 * on each read; a move or a key refreshes it (`refreshAgentReads`).
 *
 * Pressing an agent's fix posts its id alone with `to: "fix"` (`useFixMove`): the server works the fix out
 * again and moves it through the checked save. An agent it did not move keeps its row, with the reason.
 */
import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { toast } from 'sonner'

import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { movedTo } from './agent-move-copy'
import { CANNOT_RUN_KEY, CANNOT_RUN_PATH } from './agent-move-types'
import type { CannotRunRead, MoveAnswer, NotMovedAgent } from './agent-move-types'
import { useMoveAgents } from './use-move-agents'

/** Asked once the workspace is known, or known not to come: asked before, it would be asked again when it does. */
export function useAgentsCannotRun() {
  const { workspace, isLoading: workspaceLoading } = useWorkspace()
  return useQuery<CannotRunRead>({
    queryKey: [...CANNOT_RUN_KEY, workspace?.id ?? null],
    queryFn: () => apiClient.get<CannotRunRead>(CANNOT_RUN_PATH),
    enabled: workspace !== null || !workspaceLoading,
    retry: false,
    refetchOnWindowFocus: false,
  })
}

/** Why each agent was not moved, by its id. */
export type NotMovedReasons = Readonly<Record<number, string>>

function withReasons(reasons: NotMovedReasons, notMoved: readonly NotMovedAgent[]): NotMovedReasons {
  return notMoved.reduce<NotMovedReasons>((next, agent) => ({ ...next, [agent.agent_id]: agent.reason }), reasons)
}

function without(reasons: NotMovedReasons, agentId: number): NotMovedReasons {
  return Object.fromEntries(Object.entries(reasons).filter(([id]) => Number(id) !== agentId))
}

function announce(answer: MoveAnswer): void {
  if (answer.moved.length === 0) return
  toast.success(answer.moved.map((agent) => movedTo(agent.name, agent.model_id, agent.provider_label)).join(' '))
}

export interface FixMove {
  /** The agent whose fix is being moved now; null when none. */
  movingId: number | null
  notMoved: NotMovedReasons
  press: (agentId: number) => void
}

export function useFixMove(): FixMove {
  const move = useMoveAgents()
  const [movingId, setMovingId] = useState<number | null>(null)
  const [notMoved, setNotMoved] = useState<NotMovedReasons>({})
  const press = (agentId: number) => {
    setMovingId(agentId)
    setNotMoved((reasons) => without(reasons, agentId))
    move.mutate({ agentIds: [agentId], to: 'fix' }, {
      onSuccess: (answer) => {
        announce(answer)
        setNotMoved((reasons) => withReasons(reasons, answer.not_moved))
      },
      onError: (error) => setNotMoved((reasons) => ({ ...reasons, [agentId]: error.message })),
      onSettled: () => setMovingId(null),
    })
  }
  return { movingId, notMoved, press }
}
