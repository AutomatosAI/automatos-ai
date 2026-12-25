/**
 * Heartbeat API hooks (PRD-72 US-007)
 * React Query integration for heartbeat list, toggle, and the orchestrator's history.
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { apiClient } from '@/lib/api-client'

// ============= TYPES =============

export interface HeartbeatLastRun {
  status: string
  created_at: string | null
  tokens_used: number | null
}

export interface HeartbeatConfig {
  id: number
  agent_id: number
  agent_name: string
  agent_description: string | null
  enabled: boolean
  interval_minutes: number
  prompt: string
  auto_act: boolean
  timezone: string
  active_hours_start: string
  active_hours_end: string
  last_run: HeartbeatLastRun | null
  next_run_at: string | null
}

export interface HeartbeatListResponse {
  heartbeats: HeartbeatConfig[]
  total: number
}

export interface HeartbeatToggleResponse {
  id: number
  agent_id: number
  agent_name: string
  enabled: boolean
  interval_minutes: number
  message: string
}

// ============= QUERY KEYS =============

export const heartbeatQueryKeys = {
  all: ['heartbeats'] as const,
  detail: (id: number) => ['heartbeats', id] as const,
}

// ============= QUERY HOOKS =============

/**
 * Fetch all heartbeat configs for the current workspace.
 * Used by the Routines tab to render routine cards.
 */
export function useHeartbeats() {
  return useQuery<HeartbeatListResponse>({
    queryKey: heartbeatQueryKeys.all,
    queryFn: () => apiClient.request<HeartbeatListResponse>('/api/heartbeat/workspace'),
    staleTime: 15000,
    refetchInterval: 30000,
  })
}

// ============= MUTATION HOOKS =============

/**
 * Toggle a heartbeat's enabled state (pause/resume).
 * Shows toast feedback and invalidates heartbeat queries.
 */
export function useToggleHeartbeat() {
  const queryClient = useQueryClient()

  return useMutation<HeartbeatToggleResponse, Error, number>({
    mutationFn: (heartbeatId: number) =>
      apiClient.request<HeartbeatToggleResponse>(
        `/api/heartbeat/${heartbeatId}/toggle`,
        { method: 'PATCH' }
      ),
    onSuccess: (data) => {
      queryClient.invalidateQueries({ queryKey: heartbeatQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: heartbeatQueryKeys.detail(data.agent_id) })
      // The Command Centre calendar derives its routine rows from the schedule
      // feed (not from this hook), so a pause/resume must refresh that too.
      queryClient.invalidateQueries({ queryKey: ['activity', 'schedule'] })
      toast.success(data.message)
    },
    onError: (error) => {
      toast.error(error.message || 'Failed to toggle heartbeat')
    },
  })
}

// ============= ORCHESTRATOR HEARTBEAT HOOKS =============

export interface OrchestratorHeartbeatResult {
  id: number
  status: string
  findings: Array<{ check: string; detail?: string }>
  actions_taken: Array<{ tool: string; params?: Record<string, unknown> }>
  tokens_used: number
  created_at: string
}

export interface OrchestratorHeartbeatHistoryResponse {
  results: OrchestratorHeartbeatResult[]
  total: number
}

export const orchestratorHeartbeatKeys = {
  history: (limit: number) => ['orchestrator-heartbeat', 'history', limit] as const,
}

/**
 * Fetch orchestrator heartbeat history.
 */
export function useOrchestratorHeartbeatHistory(limit: number = 1) {
  return useQuery<OrchestratorHeartbeatHistoryResponse>({
    queryKey: orchestratorHeartbeatKeys.history(limit),
    queryFn: () =>
      apiClient.request<OrchestratorHeartbeatHistoryResponse>(
        `/api/heartbeat/orchestrator/history?limit=${limit}`
      ),
    staleTime: 15000,
    refetchInterval: 60000,
  })
}
