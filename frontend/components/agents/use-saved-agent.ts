'use client'

/**
 * PRD-274 — the saved agent (`GET /api/agents/{id}`) for the profile choices of its Model tab: the
 * runtime profile reads `is_system_agent` and `configuration.runtime_profile` from it, the memory
 * profile `configuration.memory_profile`.
 *
 * It is the agent page's own read (`useAgent`), not a second one: a save there refreshes it, so the
 * fields show what was just saved. Never throws: a failed read is a state the fields show. A read that
 * fails after one that worked keeps what was read.
 */

import { useMemo } from 'react'

import { useAgent } from '@/hooks/use-agent-api'

export type SavedAgentRead =
  | { status: 'loading' }
  | { status: 'failed' }
  | { status: 'ready'; detail: unknown }

const LOADING: SavedAgentRead = { status: 'loading' }
const FAILED: SavedAgentRead = { status: 'failed' }

/** The saved agent's detail, as the agent page last read it. */
export function useSavedAgent(agentId: number): SavedAgentRead {
  const { data, error } = useAgent(String(agentId))
  return useMemo(() => {
    if (data) return { status: 'ready', detail: data }
    return error ? FAILED : LOADING
  }, [data, error])
}
