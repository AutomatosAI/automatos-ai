
'use client'

/**
 * Enhanced Agent API hooks for real-time data fetching and mutations
 * Provides React Query integration with automatic caching, retries, and real-time updates
 */

import { useEffect } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import type { FleetStateResponse } from '@/lib/api-client'

import { apiClient } from "@/lib/api-client"
import { roomsQueryKeys } from '@/hooks/use-rooms'

// Agent API client using main API client
const agentApiClient = {
  // Agent endpoints
  getAgent: (id: string) => apiClient.getAgent(id),
  getAgentStats: () => apiClient.getSystemAgentStatistics(),
  deleteAgent: (id: string) => apiClient.deleteAgent(id),

  // Configuration endpoints
  updateAgentConfig: (agentId: string, config: any) => apiClient.updateAgent(agentId, config),

  // Performance endpoints
  getAgentPerformance: (agentId: string) => apiClient.getAgentPerformance(agentId),
}

// Query keys for React Query
export const agentQueryKeys = {
  // Agents
  agents: ['agents'] as const,
  agent: (id: string) => ['agents', id] as const,
  agentStats: ['agents', 'stats'] as const,
  agentPerformance: (id: string) => ['agents', id, 'performance'] as const,

  // Fleet (PRD-228): live floor read-model
  fleet: ['agents', 'fleet'] as const,
}

// ============= QUERY HOOKS =============

import { useSystemIcons } from './use-system-config-api'
import { LEGACY_CATEGORY_MAP } from '@/lib/agent-constants'

interface UseAgentsOptions {
  /** Include the workspace's system agents (e.g. Auto). Used by assignee
   *  pickers — the Roster never sets this. */
  includeWorkspaceSystem?: boolean
}

// Get all agents
export function useAgents(options: UseAgentsOptions = {}) {
  const { data: iconMappings = {} } = useSystemIcons();
  const iconKeys = Object.keys(iconMappings).sort().join(',')
  const includeSystem = options.includeWorkspaceSystem === true

  return useQuery({
    queryKey: [...agentQueryKeys.agents, iconKeys, includeSystem ? 'sys' : 'noSys'],
    queryFn: async () => {
      const agents = (await apiClient.getAgents(0, 100, {
        includeWorkspaceSystem: includeSystem,
      })) as any[];
      // Inject icon mapping based on category (normalize legacy Title Case categories)
      return agents.map((agent: any) => {
        const cat = agent.marketplace_category || agent.configuration?.category || agent.agent_type
        const normalized = LEGACY_CATEGORY_MAP[cat] || cat
        return {
          ...agent,
          premium_icon: iconMappings[normalized] || iconMappings[cat] || null
        }
      });
    },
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

// Get single agent
export function useAgent(agentId: string | null) {
  const { data: iconMappings = {} } = useSystemIcons();
  const iconKeys = Object.keys(iconMappings).sort().join(',')

  return useQuery({
    queryKey: [...agentQueryKeys.agent(agentId!), iconKeys],
    queryFn: async () => {
      const agent = await agentApiClient.getAgent(agentId!);
      const cat = agent.marketplace_category || agent.configuration?.category || agent.agent_type
      const normalized = LEGACY_CATEGORY_MAP[cat] || cat
      return {
        ...agent,
        premium_icon: iconMappings[normalized] || iconMappings[cat] || null
      };
    },
    enabled: !!agentId,
    refetchInterval: 10000,
  })
}

// Get agent statistics
export function useAgentStats() {
  return useQuery({
    queryKey: agentQueryKeys.agentStats,
    queryFn: () => agentApiClient.getAgentStats(),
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
      void queryClient.invalidateQueries({ queryKey: agentQueryKeys.fleet })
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
    queryFn: () => agentApiClient.getAgentPerformance(agentId!),
    enabled: !!agentId,
    refetchInterval: 10000,
  })
}

// ============= MUTATION HOOKS =============

// Delete agent
export function useDeleteAgent() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: (id) => agentApiClient.deleteAgent(id),
    onSuccess: (data, agentId) => {
      // Remove from cache and invalidate lists
      queryClient.removeQueries({ queryKey: agentQueryKeys.agent(agentId) })
      queryClient.invalidateQueries({ queryKey: agentQueryKeys.agents })
      queryClient.invalidateQueries({ queryKey: agentQueryKeys.agentStats })
      toast.success('Agent deleted successfully!')
      return data
    },
    onError: (error) => {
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
      agentApiClient.updateAgentConfig(agentId, config),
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
