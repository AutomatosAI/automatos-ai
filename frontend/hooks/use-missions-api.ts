/**
 * Mission Control React Query Hooks — PRD-82A
 *
 * Data fetching for missions API. Uses same patterns as
 * use-reports-api.ts and use-board-tasks-api.ts.
 */

import { useCallback, useRef } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import { TERMINAL_RUN_STATES } from '@/types/missions'
import type {
  MissionListResponse,
  MissionDetailResponse,
  MissionApproveRequest,
  MissionRejectRequest,
  MissionPlanEditRequest,
  MissionCreateRequest,
  MissionResponse,
  MissionSettingsRequest,
  MissionSettingsResponse,
  RunState,
  SaveAsRoutineRequest,
  SaveAsRoutineResponse,
} from '@/types/missions'
import { playbookKeys } from './use-playbook-api'

// ── Query Keys ────────────────────────────────────────────────

export const missionQueryKeys = {
  all: ['missions'] as const,
  list: (filters: MissionFilters) => ['missions', 'list', filters] as const,
  detail: (id: string) => ['missions', id] as const,
  field: (id: string) => ['missions', id, 'field'] as const,
}

// ── Filter Types ──────────────────────────────────────────────

export interface MissionFilters {
  state?: RunState
  limit?: number
  offset?: number
}

// ── List Missions ─────────────────────────────────────────────

export function useMissions(filters: MissionFilters = {}) {
  const params = new URLSearchParams()
  if (filters.state) params.set('state', filters.state)
  if (filters.limit) params.set('limit', String(filters.limit))
  if (filters.offset) params.set('offset', String(filters.offset))

  const queryString = params.toString()
  const endpoint = queryString ? `/api/missions?${queryString}` : '/api/missions'

  return useQuery<MissionListResponse>({
    queryKey: missionQueryKeys.list(filters),
    queryFn: () => apiClient.request<MissionListResponse>(endpoint),
    staleTime: 15_000,
    refetchInterval: 30_000,
  })
}

// ── Mission Detail ────────────────────────────────────────────

const MISSION_POLL_MS = 10_000
const FIELD_POLL_MS = 8_000

/** When a query last got an answer, as react-query keeps it. */
interface ReadAt {
  readonly state: { readonly dataUpdatedAt: number }
}

function isFinished(mission: MissionDetailResponse | undefined): boolean {
  return mission !== undefined && TERMINAL_RUN_STATES.includes(mission.state)
}

/**
 * How often a Mission is read again: every ten seconds while it can still change. Its last events and its cost are
 * written just after it finishes, so it is read once more after that, then left alone.
 */
function useMissionPoll() {
  const finished = useRef<{ readonly id: string; readonly seenAt: number } | null>(null)
  return useCallback((mission: MissionDetailResponse | undefined, { state }: ReadAt): number | false => {
    if (mission === undefined || !isFinished(mission)) {
      finished.current = null
      return MISSION_POLL_MS
    }
    if (finished.current?.id !== mission.id) finished.current = { id: mission.id, seenAt: state.dataUpdatedAt }
    return state.dataUpdatedAt > finished.current.seenAt ? false : MISSION_POLL_MS
  }, [])
}

export function useMission(id: string | null) {
  const poll = useMissionPoll()
  return useQuery<MissionDetailResponse>({
    queryKey: missionQueryKeys.detail(id!),
    queryFn: () => apiClient.request<MissionDetailResponse>(`/api/missions/${id}`),
    enabled: !!id,
    staleTime: 5_000,
    refetchInterval: poll,
  })
}

// ── Mission Field (PRD-108 Visualizer) ───────────────────────

export interface FieldPattern {
  id: string
  key: string
  value: string
  agent_id: number
  strength: number
  decayed_strength: number
  access_count: number
  created_at: string
  last_accessed: string
  is_archived: boolean
  // PRD-166 S1: provenance + soft-archive surfaced for the inspector.
  mission_id?: string | null
  expired_at?: string | null
}

// PRD-166 S4: retrieval-trace — which patterns fired for a query and why.
export interface FieldTraceHit {
  id: string
  key: string
  value: string
  score: number
  cosine_similarity: number
  decayed_strength: number
  agent_id: number
  mission_id?: string | null
}

export interface FieldTraceResponse {
  field_id: string | null
  query: string
  results: FieldTraceHit[]
}

export interface FieldStability {
  stability: number
  pattern_count: number
  avg_strength: number
  organization?: number
  active_patterns?: number
  decayed_patterns?: number
}

export interface FieldMetrics {
  total_injections: number
  total_queries: number
  avg_query_latency_ms: number
  avg_results_per_query: number
  injections_by_agent: Record<number, number>
  queries_by_agent: Record<number, number>
}

export type MissionFieldStatus =
  | 'not_created'
  | 'missing'
  | 'empty'
  | 'active'
  | 'unavailable'

export interface MissionFieldResponse {
  status?: MissionFieldStatus
  field_id: string | null
  backend: string | null
  patterns: FieldPattern[]
  stability: FieldStability
  metrics: FieldMetrics | null
}

export type FieldScope = 'mission' | 'workspace'

/**
 * A Mission's field, read again while its Mission runs. Once the Mission (as `useMission` last read it) has finished,
 * the field is read one last time and left alone. The workspace's field holds other Missions' work, so it is always
 * read again.
 */
export function useMissionField(id: string | null, enabled = true, scope: FieldScope = 'mission') {
  const queryClient = useQueryClient()
  const poll = (_field: MissionFieldResponse | undefined, { state }: ReadAt): number | false => {
    const mission = queryClient.getQueryState<MissionDetailResponse>(missionQueryKeys.detail(id!))
    const settled = scope === 'mission' && mission !== undefined && isFinished(mission.data)
    return settled && state.dataUpdatedAt > mission.dataUpdatedAt ? false : FIELD_POLL_MS
  }
  return useQuery<MissionFieldResponse>({
    queryKey: [...missionQueryKeys.field(id!), scope],
    queryFn: () =>
      apiClient.request<MissionFieldResponse>(`/api/missions/${id}/field?scope=${scope}`),
    enabled: !!id && enabled,
    staleTime: 5_000,
    refetchInterval: poll,
  })
}

// PRD-166 S4: run a retrieval-trace query against a mission's field for the
// inspector (which patterns fire for a given query, and why).
export function useFieldQuery(missionId: string | null) {
  return useMutation<FieldTraceResponse, Error, { query: string; topK?: number }>({
    mutationFn: ({ query, topK }) =>
      apiClient.request<FieldTraceResponse>(`/api/missions/${missionId}/field/query`, {
        method: 'POST',
        body: JSON.stringify({ query, top_k: topK ?? 0 }) as unknown as BodyInit,
      }),
  })
}

// ── Create Mission ────────────────────────────────────────────

export function useCreateMission() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, MissionCreateRequest>({
    mutationFn: (body) =>
      apiClient.request<MissionResponse>('/api/missions', {
        method: 'POST',
        body: body as unknown as BodyInit,
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
    },
  })
}

// ── Approve Plan ──────────────────────────────────────────────

export function useApproveMission() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, { id: string; body?: MissionApproveRequest }>({
    mutationFn: ({ id, body }) =>
      apiClient.request<MissionResponse>(`/api/missions/${id}/approve`, {
        method: 'POST',
        body: (body ?? {}) as unknown as BodyInit,
      }),
    onSuccess: (_data, { id }) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
    },
  })
}

// ── Reject Plan ───────────────────────────────────────────────

export function useRejectMission() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, { id: string; body: MissionRejectRequest }>({
    mutationFn: ({ id, body }) =>
      apiClient.request<MissionResponse>(`/api/missions/${id}/reject`, {
        method: 'POST',
        body: body as unknown as BodyInit,
      }),
    onSuccess: (_data, { id }) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
    },
  })
}

// ── Edit Plan (PRD-163 S4/Q57: approval-time task/agent edits) ─

export function useUpdateMissionPlan() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, { id: string; body: MissionPlanEditRequest }>({
    mutationFn: ({ id, body }) =>
      apiClient.request<MissionResponse>(`/api/missions/${id}/plan`, {
        method: 'PATCH',
        body: body as unknown as BodyInit,
      }),
    onSuccess: (_data, { id }) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
    },
  })
}

// ── Update Settings (F282: "Check each step with me") ────────

export function useUpdateMissionSettings() {
  const queryClient = useQueryClient()

  return useMutation<MissionSettingsResponse, Error, { id: string; body: MissionSettingsRequest }>({
    mutationFn: ({ id, body }) =>
      apiClient.request<MissionSettingsResponse>(`/api/missions/${id}/settings`, {
        method: 'PATCH',
        body: body as unknown as BodyInit,
      }),
    onSuccess: (_data, { id }) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
    },
  })
}

// ── Pause ─────────────────────────────────────────────────────

export function usePauseMission() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, string>({
    mutationFn: (id) =>
      apiClient.request<MissionResponse>(`/api/missions/${id}/pause`, {
        method: 'POST',
      }),
    onSuccess: (_data, id) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
    },
  })
}

// ── Resume ────────────────────────────────────────────────────

export function useResumeMission() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, string>({
    mutationFn: (id) =>
      apiClient.request<MissionResponse>(`/api/missions/${id}/resume`, {
        method: 'POST',
      }),
    onSuccess: (_data, id) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
    },
  })
}

// ── Cancel ────────────────────────────────────────────────────

export function useCancelMission() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, string>({
    mutationFn: (id) =>
      apiClient.request<MissionResponse>(`/api/missions/${id}/cancel`, {
        method: 'POST',
      }),
    onSuccess: (_data, id) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
    },
  })
}

// ── Delete Mission ───────────────────────────────────────────

export function useDeleteMission() {
  const queryClient = useQueryClient()

  return useMutation<void, Error, string>({
    mutationFn: (id) =>
      apiClient.request<void>(`/api/missions/${id}`, {
        method: 'DELETE',
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
    },
  })
}

// ── Replan Failed Mission (PRD-82B US-005) ───────────────────

export function useReplanMission() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, { id: string; notes?: string }>({
    mutationFn: ({ id, notes }) =>
      apiClient.request<MissionResponse>(`/api/missions/${id}/replan`, {
        method: 'POST',
        body: (notes ? { notes } : {}) as unknown as BodyInit,
      }),
    onSuccess: (_data, { id }) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
    },
  })
}

// ── Re-run Mission (clone goal + config into new mission) ────

export function useRerunMission() {
  const queryClient = useQueryClient()

  return useMutation<MissionResponse, Error, MissionCreateRequest>({
    mutationFn: (body) =>
      apiClient.request<MissionResponse>('/api/missions', {
        method: 'POST',
        body: body as unknown as BodyInit,
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
    },
  })
}

// ── Save as Routine (PRD-82B US-008) ─────────────────────────

export function useSaveAsRoutine() {
  const queryClient = useQueryClient()

  return useMutation<SaveAsRoutineResponse, Error, { id: string; body: SaveAsRoutineRequest }>({
    mutationFn: ({ id, body }) =>
      apiClient.request<SaveAsRoutineResponse>(`/api/missions/${id}/save-as-routine`, {
        method: 'POST',
        body: body as unknown as BodyInit,
      }),
    onSuccess: (_data, { id }) => {
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.all })
      queryClient.invalidateQueries({ queryKey: missionQueryKeys.detail(id) })
      // The library keeps a loaded list for five minutes: ask again, the new Playbook is in it.
      queryClient.invalidateQueries({ queryKey: playbookKeys.lists() })
    },
  })
}
