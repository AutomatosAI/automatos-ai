'use client'

/**
 * PRD-289 Wave 1 (US-108) — who may be added to a room: the workspace's people (the Team page's own read,
 * `GET /api/workspaces/{id}/team/members`, whose `user_id` is the person's users.id) and its agents, Auto included
 * (`GET /api/agents/?include_workspace_system=true`, the assignee pickers' read). Each is asked only when the picker
 * offers it: people never on the one-person edition (D10), agents only to someone who may run them. The server
 * refuses anyone who may not join, with its own sentence.
 */
import { useQuery } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import type { RoomCandidate } from '@/lib/rooms/types'
import { roomsQueryKeys } from './use-rooms'

interface TeamMemberRow {
  readonly user_id: number | string
  readonly name: string | null
  readonly email: string | null
}

interface AgentRow {
  readonly id: number | string
  readonly name?: string | null
  readonly job_title?: string | null
  readonly description?: string | null
}

export const CANDIDATES_FAILED = 'The people and agents who can join could not be loaded.'
const AGENTS_LISTED = 100
const CANDIDATES_STALE_MS = 30_000

function toNumber(value: number | string): number | null {
  const id = typeof value === 'number' ? value : Number.parseInt(value, 10)
  return Number.isInteger(id) && id > 0 ? id : null
}

/** Team rows as people a room can hold. */
export function peopleFrom(rows: readonly TeamMemberRow[]): readonly RoomCandidate[] {
  return rows.flatMap((row) => {
    const id = toNumber(row.user_id)
    const name = row.name?.trim() || row.email?.trim() || ''
    return id === null || !name ? [] : [{ type: 'user' as const, id, name }]
  })
}

/** Agent rows as agents a room can hold. */
export function agentsFrom(rows: readonly AgentRow[]): readonly RoomCandidate[] {
  return rows.flatMap((row) => {
    const id = toNumber(row.id)
    const name = row.name?.trim() ?? ''
    const purpose = row.job_title?.trim() || row.description?.trim() || null
    return id === null || !name ? [] : [{ type: 'agent' as const, id, name, ...(purpose ? { purpose } : {}) }]
  })
}

export interface CandidateNeeds {
  readonly workspaceId: string | null
  readonly people: boolean
  readonly agents: boolean
}

/** The people and agents to offer, each read only when it is offered. */
export function useRoomCandidates({ workspaceId, people, agents }: CandidateNeeds) {
  const peopleQuery = useQuery({
    queryKey: roomsQueryKeys.people(workspaceId ?? ''),
    queryFn: async () => peopleFrom(await apiClient.get<TeamMemberRow[]>(`/api/workspaces/${encodeURIComponent(workspaceId as string)}/team/members`)),
    enabled: people && Boolean(workspaceId),
    staleTime: CANDIDATES_STALE_MS,
    retry: false,
  })
  const agentsQuery = useQuery({
    queryKey: roomsQueryKeys.agents(workspaceId ?? ''),
    queryFn: async () => agentsFrom((await apiClient.getAgents(0, AGENTS_LISTED, { includeWorkspaceSystem: true })) as AgentRow[]),
    enabled: agents && Boolean(workspaceId),
    staleTime: CANDIDATES_STALE_MS,
    retry: false,
  })
  return {
    people: people ? peopleQuery.data ?? [] : [],
    agents: agents ? agentsQuery.data ?? [] : [],
    loading: (people && peopleQuery.isFetching) || (agents && agentsQuery.isFetching),
    error: (people ? peopleQuery.error : null) ?? (agents ? agentsQuery.error : null),
  }
}
