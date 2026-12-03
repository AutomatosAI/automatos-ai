'use client'

/**
 * PRD-290 — the agent page's reads, through the existing hooks only:
 * - the open agent, `useAgent` (`GET /api/agents/{id}`), and its model_config, `useAgentModelConfig`, the
 *   two reads the Configure popup made; the page draws once both have answered;
 * - the list, `useAgents` (`GET /api/agents/`), which also carries today's cannot-run sentence;
 * - PRD-287 §4.7's read of the agents that cannot run, `useAgentsCannotRun`.
 * A 404 for the open agent means it no longer exists; any other failure before it loaded is "failed".
 */
import { useCallback, useMemo } from 'react'

import { useAgentsCannotRun } from '@/components/settings/models/agents/use-agents-cannot-run'
import type { CannotRunRead } from '@/components/settings/models/agents/agent-move-types'
import { useAgent, useAgents } from '@/hooks/use-agent-api'
import { useAgentModelConfig } from '@/hooks/use-model-api'
import type { ApiHttpError } from '@/lib/api-client'
import { asPageAgent, asPageAgents } from './agent-page-types'
import type { PageAgent } from './agent-page-types'

const NOT_FOUND_STATUS = 404

export type OpenAgentLoad =
  | { readonly state: 'loading' }
  | { readonly state: 'not-found' }
  | { readonly state: 'failed'; readonly retry: () => void }
  | { readonly state: 'ready'; readonly agent: PageAgent; readonly modelRead: unknown; readonly refetch: () => void }

function isNotFound(error: unknown): boolean {
  return (error as ApiHttpError | null)?.status === NOT_FOUND_STATUS
}

/** Which state the open agent is in, from its two reads. */
export function openAgentState(input: {
  readonly agentId: number | null
  readonly agent: PageAgent | null
  readonly agentError: unknown
  readonly modelLoaded: boolean
  readonly modelError: unknown
}): 'loading' | 'not-found' | 'failed' | 'ready' {
  if (input.agentId === null || isNotFound(input.agentError) || isNotFound(input.modelError)) return 'not-found'
  if (input.agent && input.modelLoaded) return 'ready'
  if (input.agentError || input.modelError) return 'failed'
  return 'loading'
}

/** The open agent and its model_config; the agent's `unavailable` is taken from the list's row. */
export function useOpenAgent(agentId: number | null, listed: readonly PageAgent[]): OpenAgentLoad {
  const agentQuery = useAgent(agentId === null ? null : String(agentId))
  const modelQuery = useAgentModelConfig(agentId)
  const fromApi = useMemo(() => asPageAgent(agentQuery.data), [agentQuery.data])
  const unavailable = listed.find((row) => row.id === agentId)?.unavailable ?? null
  const agent = useMemo(() => (fromApi ? { ...fromApi, unavailable: fromApi.unavailable ?? unavailable } : null), [fromApi, unavailable])
  const state = openAgentState({
    agentId,
    agent,
    agentError: agentQuery.data ? null : agentQuery.error,
    modelLoaded: modelQuery.data !== undefined,
    modelError: modelQuery.data !== undefined ? null : modelQuery.error,
  })
  const refetchAgent = agentQuery.refetch
  const refetchModel = modelQuery.refetch
  const refetch = useCallback(() => { void refetchAgent(); void refetchModel() }, [refetchAgent, refetchModel])
  if (state === 'ready' && agent) return { state, agent, modelRead: modelQuery.data, refetch }
  if (state === 'failed') return { state, retry: refetch }
  return { state: state === 'ready' ? 'loading' : state }
}

export interface AgentListData {
  readonly agents: readonly PageAgent[]
  readonly loading: boolean
  readonly failed: boolean
  /** PRD-287's read; null until it answers, or when it could not be read (the list stands either way). */
  readonly cannotRunRead: CannotRunRead | null
}

export function useAgentListData(): AgentListData {
  const list = useAgents()
  const cannotRun = useAgentsCannotRun()
  const agents = useMemo(() => asPageAgents(list.data), [list.data])
  return {
    agents,
    loading: list.data === undefined && !list.error,
    failed: list.data === undefined && Boolean(list.error),
    cannotRunRead: cannotRun.data ?? null,
  }
}
