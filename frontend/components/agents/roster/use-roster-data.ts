'use client'

/**
 * PRD-290 §4.8 — the Roster's reads, fed as the agent page feeds its list: `useAgentListData` (the agent
 * list with today's cannot-run sentence, and PRD-287's cannot-run read), the workspace's role for the fixes,
 * and the pins. Refresh reads both again. The list hook's own `useAgents` and `useAgentsCannotRun` are the
 * same queries the page uses, so the answers are shared, not read twice.
 */
import { useCallback, useMemo } from 'react'

import { useAgentsCannotRun } from '@/components/settings/models/agents/use-agents-cannot-run'
import { useWorkspace } from '@/components/workspace-provider'
import { useAgents } from '@/hooks/use-agent-api'
import { usePinnedAgents } from '@/hooks/use-pinned-agents'
import { useAgentListData } from '../page/use-agent-page-data'
import { rosterEntries } from './roster-model'
import type { RosterEntry } from './roster-model'

export interface RosterData {
  readonly entries: readonly RosterEntry[]
  /** True until the list first answers. */
  readonly loading: boolean
  /** True while a read of the list is in flight (Refresh spins). */
  readonly fetching: boolean
  /** The list's failure (its `status` is the HTTP status), or null. */
  readonly error: unknown
  readonly canEdit: boolean
  refresh(): void
}

export function useRosterData(): RosterData {
  const { workspace, canEdit } = useWorkspace()
  const { pinnedIds } = usePinnedAgents(workspace?.id?.toString() ?? '')
  const list = useAgentListData()
  const agentsQuery = useAgents()
  const cannotRunQuery = useAgentsCannotRun()
  const role = workspace?.role
  const entries = useMemo(
    () => rosterEntries(list.agents, list.cannotRunRead, { canEdit, role }, pinnedIds),
    [list.agents, list.cannotRunRead, canEdit, role, pinnedIds],
  )
  const refetchAgents = agentsQuery.refetch
  const refetchCannotRun = cannotRunQuery.refetch
  const refresh = useCallback(() => {
    void refetchAgents()
    void refetchCannotRun()
  }, [refetchAgents, refetchCannotRun])
  return {
    entries,
    loading: list.loading,
    fetching: Boolean(agentsQuery.isFetching),
    error: agentsQuery.error ?? null,
    canEdit,
    refresh,
  }
}
