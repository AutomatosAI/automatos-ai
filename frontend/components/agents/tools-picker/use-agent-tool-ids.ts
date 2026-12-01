'use client'

/**
 * PRD-286 Wave 3 — the ticked app ids of a form that edits an existing agent and stays open while
 * the agent is read again (the configuration page: `useAgent` polls every 10 s, and a connect
 * changes the read).
 *
 * The agent's apps load into the form whenever its read arrives or the agent changes, unless the
 * person has changed the ticks for this agent since the last load, save or discard. The guard is
 * about the ticks alone: an edit to any other field never stops the apps loading, so a save can
 * never send an empty or partial `tool_ids` that switches the agent's apps off.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { assignedToolIds } from './agent-tool'
import type { IdsUpdater, ToolIdsUpdate } from './agent-tools-picker'

export interface AgentToolIds {
  readonly ids: number[]
  /** The person changed the ticks (a tick, or a connect that ticked an app). */
  readonly update: ToolIdsUpdate
  /** Saved: the next agent read loads the ticks again. */
  readonly saved: () => void
  /** Discarded: the agent's apps load again now. */
  readonly discard: () => void
}

export function useAgentToolIds(agent: unknown, agentKey: string | null): AgentToolIds {
  const [ids, setIds] = useState<number[]>([])
  /** The agent whose ticks the person changed since the last load, save or discard. */
  const changedFor = useRef<string | null>(null)

  useEffect(() => {
    if (agentKey !== null && changedFor.current === agentKey) return
    changedFor.current = null
    setIds(assignedToolIds(agent))
  }, [agent, agentKey])

  const update: ToolIdsUpdate = useCallback((change: IdsUpdater) => {
    changedFor.current = agentKey
    setIds((prev) => change(prev))
  }, [agentKey])

  const saved = useCallback(() => {
    changedFor.current = null
  }, [])

  const discard = useCallback(() => {
    changedFor.current = null
    setIds(assignedToolIds(agent))
  }, [agent])

  return { ids, update, saved, discard }
}
