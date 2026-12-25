'use client'

/**
 * The agent hooks: the workspace's agents, one agent, their counts and live state, and the changes made to them.
 */

import { useCallback, useEffect } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { roomsQueryKeys } from '@/hooks/use-rooms'
import { LEGACY_CATEGORY_MAP } from '@/lib/agent-constants'
import { apiClient } from '@/lib/api-client'
import type { FleetStateResponse } from '@/lib/api-client'

import { AGENTS_KEY, fetchAllAgents } from './agent-roster'
import { useSystemIcons } from './use-system-config-api'

// Query keys for React Query
export const agentQueryKeys = {
  /** The whole family: the list, each agent, their counts, the fleet. */
  agents: AGENTS_KEY,
  agentList: (includeSystem: boolean) => [...AGENTS_KEY, 'list', includeSystem ? 'sys' : 'noSys'] as const,
  agent: (id: string) => [...AGENTS_KEY, id] as const,
  agentStats: [...AGENTS_KEY, 'stats'] as const,
  agentPerformance: (id: string) => [...AGENTS_KEY, id, 'performance'] as const,

  // Fleet (PRD-228): live floor read-model
  fleet: [...AGENTS_KEY, 'fleet'] as const,
}

type IconMappings = Readonly<Record<string, string>>

const NO_ICONS: IconMappings = {}

/** The agent with the icon its category maps to (legacy Title Case categories count as today's), or null. */
function withIcon(agent: any, icons: IconMappings) {
  const category = agent.marketplace_category || agent.configuration?.category || agent.agent_type
  const normalized = LEGACY_CATEGORY_MAP[category] || category
  return { ...agent, premium_icon: icons[normalized] || icons[category] || null }
}

/** The host's icon mappings. They are laid over cached agents, never part of a query's key: they answer on their own
 *  time, and a key that waited for them would read the agents twice. */
function useIconMappings(): IconMappings {
  return useSystemIcons().data ?? NO_ICONS
}

// ============= QUERY HOOKS =============

interface UseAgentsOptions {
  /** Include the workspace's system agents (e.g. Auto). Used by assignee
   *  pickers — the Roster never sets this. */
  includeWorkspaceSystem?: boolean
}

// Get all agents
export function useAgents(options: UseAgentsOptions = {}) {
  const icons = useIconMappings()
  const includeSystem = options.includeWorkspaceSystem === true

  return useQuery({
    queryKey: agentQueryKeys.agentList(includeSystem),
    queryFn: () => fetchAllAgents({ includeWorkspaceSystem: includeSystem }),
    select: useCallback((agents: any[]) => agents.map((agent) => withIcon(agent, icons)), [icons]),
    refetchInterval: false, // Disable automatic refetching
    staleTime: 30000, // Cache for 30 seconds, allows manual refresh
    refetchOnWindowFocus: false, // Don't refetch on window focus
  })
}

/**
 * Variant of useAgents() that includes the workspace's hidden Auto so it
 * can be selected as a task assignee. Use this in board pickers, task
 * dialogs, and agent dropdowns where Auto should appear; never in the
 * Roster (which deliberately hides it).
 */
export function useAssignableAgents() {
  return useAgents({ includeWorkspaceSystem: true })
}

/**
 * One agent. Not polled: every change made here invalidates it, so does the end of a turn in Auto's floating panel, and
 * coming back to the window reads a stale one again.
 * Opening its page always reads it, showing the kept one meanwhile: it may have changed elsewhere (switching a module
 * off pauses the module's agents).
 */
export function useAgent(agentId: string | null) {
  const icons = useIconMappings()

  return useQuery({
    queryKey: agentQueryKeys.agent(agentId!),
    queryFn: (): Promise<any> => apiClient.getAgent(agentId!),
    select: useCallback((agent: any) => withIcon(agent, icons), [icons]),
    enabled: !!agentId,
    refetchOnMount: 'always',
  })
}

// Get agent statistics
export function useAgentStats() {
  return useQuery({
    queryKey: agentQueryKeys.agentStats,
    queryFn: () => apiClient.getSystemAgentStatistics(),
    refetchInterval: 30000,
    staleTime: 15000,
  })
}

// PRD-228: live fleet state. Polls on the same 10s cadence as mission detail,
// and ALSO refetches immediately when the board stream fans out an agent move
// (`automatos:board-changed`) so a pickup/handoff shows without waiting a tick.
export const FLEET_POLL_MS = 10000

export function useFleetState(enabled: boolean = true) {
  const queryClient = useQueryClient()

  const query = useQuery<FleetStateResponse>({
    queryKey: agentQueryKeys.fleet,
    queryFn: () => apiClient.getFleetState(),
    refetchInterval: FLEET_POLL_MS,
    staleTime: FLEET_POLL_MS / 2,
    enabled,
  })

  useEffect(() => {
    if (!enabled || typeof window === 'undefined') return
    const onBoardChanged = () => {
      // Several tickets can change at once; one refetch in flight is enough.
      void queryClient.invalidateQueries({ queryKey: agentQueryKeys.fleet }, { cancelRefetch: false })
    }
    window.addEventListener('automatos:board-changed', onBoardChanged)
    return () => window.removeEventListener('automatos:board-changed', onBoardChanged)
  }, [enabled, queryClient])

  return query
}

// Get agent performance
export function useAgentPerformance(agentId: string | null) {
  return useQuery({
    queryKey: agentQueryKeys.agentPerformance(agentId!),
    queryFn: () => apiClient.getAgentPerformance(agentId!),
    enabled: !!agentId,
    refetchInterval: 10000,
  })
}

// ============= MUTATION HOOKS =============

// Delete agent
export function useDeleteAgent() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: (id: string) => apiClient.deleteAgent(id),
    onSuccess: (data, agentId) => {
      // Remove from cache and invalidate lists
      queryClient.removeQueries({ queryKey: agentQueryKeys.agent(agentId) })
      queryClient.invalidateQueries({ queryKey: agentQueryKeys.agents })
      queryClient.invalidateQueries({ queryKey: agentQueryKeys.agentStats })
      toast.success('Agent deleted successfully!')
      return data
    },
    onError: (error: Error) => {
      toast.error(`Failed to delete agent: ${error.message}`)
      throw error
    },
  })
}

// Update agent configuration
export function useUpdateAgentConfig() {
  const queryClient = useQueryClient()

  return useMutation({
    // A read of the agent that started before the update would land after it with the old record and put
    // the old values back on the page; cancel it, as react-query's optimistic-update pattern does.
    onMutate: async ({ agentId }: { agentId: string; config: any }) => {
      await queryClient.cancelQueries({ queryKey: agentQueryKeys.agent(agentId) })
    },
    mutationFn: ({ agentId, config }: { agentId: string; config: any }) =>
      apiClient.updateAgent(agentId, config),
    onSuccess: (data) => {
      // The whole agents family: the agent's own read and the list (its rows, the Roster, the list-borne
      // cannot-run sentence) both carry the name and status; the caller says what was saved
      queryClient.invalidateQueries({ queryKey: agentQueryKeys.agents })
      queryClient.invalidateQueries({ queryKey: roomsQueryKeys.all })
      return data
    },
    onError: (error) => {
      throw error
    },
  })
}
