'use client'

/**
 * The lists the forms of the developer blocks pick from: the workspace's agents and its active credentials. The forms
 * start closed, so nothing is read until one is shown, and the forms share what was read. A list that could not be
 * read is empty: the agents can still be typed by number.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { fetchAllAgents } from '@/hooks/agent-roster'
import { agentQueryKeys } from '@/hooks/use-agent-api'
import { useWorkspace } from '@/hooks/use-workspace'
import type { Credential } from '@/lib/api/credentials'
import { listAllCredentials } from '@/lib/api/list-all-credentials'
import type { McpWorkspaceAgent } from './mcp-connector-types'

const AGENTS_STALE_MS = 30_000
const NO_AGENTS: readonly McpWorkspaceAgent[] = []
const NO_CREDENTIALS: readonly Credential[] = []

interface AgentRow {
  readonly id?: number | string
  readonly name?: string | null
}

function pickableAgents(rows: readonly AgentRow[]): readonly McpWorkspaceAgent[] {
  return rows.flatMap((row) => {
    const id = Number(row?.id)
    return Number.isInteger(id) && id > 0 ? [{ id, name: row.name?.trim() || `Agent #${id}` }] : []
  })
}

/** Every agent of the workspace, read while `formShown`: the same list, under the same key, as useAgents keeps. */
export function useFormAgents(formShown: boolean): readonly McpWorkspaceAgent[] {
  const { data } = useQuery({
    queryKey: agentQueryKeys.agentList(false),
    queryFn: () => fetchAllAgents({ includeWorkspaceSystem: false }),
    select: pickableAgents,
    enabled: formShown,
    staleTime: AGENTS_STALE_MS,
    refetchOnWindowFocus: false,
  })
  return data ?? NO_AGENTS
}

export interface FormCredentials {
  readonly credentials: readonly Credential[]
  /** Changes the list in place, for a credential just created in a form. */
  readonly setCredentials: (change: (credentials: readonly Credential[]) => readonly Credential[]) => void
}

/** The workspace's active credentials, read each time a form is shown: they are added and removed in Settings. */
export function useFormCredentials(formShown: boolean): FormCredentials {
  const { workspaceId } = useWorkspace()
  const queryClient = useQueryClient()
  const { data } = useQuery<readonly Credential[]>({
    queryKey: ['credentials', 'active', workspaceId],
    queryFn: () => listAllCredentials({ active_only: true }),
    enabled: formShown,
    staleTime: 0,
    refetchOnWindowFocus: false,
  })
  const setCredentials = useCallback<FormCredentials['setCredentials']>(
    (change) => {
      queryClient.setQueryData<readonly Credential[]>(['credentials', 'active', workspaceId], (now) => change(now ?? NO_CREDENTIALS))
    },
    [queryClient, workspaceId],
  )
  return { credentials: data ?? NO_CREDENTIALS, setCredentials }
}
