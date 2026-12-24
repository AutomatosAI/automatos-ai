/**
 * Memory Explorer API hooks (PRD-77)
 * React Query integration for browsing, searching, and managing memories.
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { apiClient } from '@/lib/api-client'

// ============= TYPES =============

export type MemoryLayer = 'l2' | 'l3'

export type MemoryContentType =
  | 'transcript'
  | 'mission_summary'
  | 'task_failure'
  | 'retry_recovery'
  | 'exchange'
  | 'playbook_execution'
  | string

export interface MemoryItem {
  id: string
  content: string
  score: number | null
  metadata: Record<string, any> | null
  created_at: string | null
  updated_at: string | null
  tier?: 'global' | 'agent' | 'daily' | 'short_term'
  layer?: MemoryLayer
  content_type?: MemoryContentType | null
  importance?: number | null
}

export interface MemoryBrowseResponse {
  success: boolean
  memories: MemoryItem[]
  total: number
  source: string
  search_query: string | null
}

export interface MemoryHealthResponse {
  success: boolean
  mem0_available: boolean
  total_memories: number
  oldest_memory: string | null
  newest_memory: string | null
  search_effectiveness: {
    total_searches: number
    hits: number
    hit_rate: number
  }
  health_status: 'healthy' | 'degraded' | 'unavailable'
  /** Why memory is not working, in words to show the owner (e.g. no embeddings key); null when it works. */
  reason?: string | null
}

export interface MemoryStatsResponse {
  system_stats: {
    total_memories: number
    memory_levels: Record<string, number>
    memory_types: Record<string, number>
    agents_with_memories: number
    source: string
  }
  access_metrics: {
    total_accesses: number
    hit_rate: number
    cache_utilization: number
  }
  is_real_data: boolean
  timestamp: string
}

export interface MemoryConsolidateResponse {
  success: boolean
  merged_memory_id?: string
  deleted_count?: number
  message?: string
  error?: string
}

export interface MemoryFilters {
  query?: string
  limit?: number
  /** CSV filter restricted to L2 (transcript, mission_summary, task_failure, retry_recovery). */
  content_type?: string
  /** Layer scope: "l2" (short-term only), "l3" (Mem0 facts only), or undefined for both. */
  tier?: 'l2' | 'l3' | 'all'
}

// ============= QUERY KEYS =============

export const memoryQueryKeys = {
  all: ['memory-explorer'] as const,
  browse: (filters: MemoryFilters) => ['memory-explorer', 'browse', filters] as const,
  health: () => ['memory-explorer', 'health'] as const,
  stats: () => ['memory-explorer', 'stats'] as const,
}

// ============= QUERY HOOKS =============

/**
 * Browse/search memories with optional query.
 */
export function useMemoryBrowse(filters: MemoryFilters = {}) {
  const params = new URLSearchParams()
  if (filters.query) params.set('query', filters.query)
  if (filters.limit) params.set('limit', String(filters.limit))
  if (filters.content_type) params.set('content_type', filters.content_type)
  if (filters.tier && filters.tier !== 'all') params.set('tier', filters.tier)

  const qs = params.toString()

  return useQuery<MemoryBrowseResponse>({
    queryKey: memoryQueryKeys.browse(filters),
    queryFn: () =>
      apiClient.request<MemoryBrowseResponse>(`/api/v1/memory/browse${qs ? `?${qs}` : ''}`),
    staleTime: 15000,
    refetchInterval: 60000,
  })
}

/**
 * Get memory health report.
 */
export function useMemoryHealth() {
  return useQuery<MemoryHealthResponse>({
    queryKey: memoryQueryKeys.health(),
    queryFn: () => apiClient.request<MemoryHealthResponse>('/api/v1/memory/health'),
    staleTime: 30000,
    refetchInterval: 120000,
  })
}

/**
 * Get memory stats (total, by type, by level).
 */
export function useMemoryExplorerStats() {
  return useQuery<MemoryStatsResponse>({
    queryKey: memoryQueryKeys.stats(),
    queryFn: () => apiClient.request<MemoryStatsResponse>('/api/v1/memory/stats/real'),
    staleTime: 30000,
    refetchInterval: 60000,
  })
}

// ============= MUTATION HOOKS =============

/** What deleting some memories came to: the ones that went, the ones still kept, and the first reason given. */
export interface MemoriesDeleted {
  readonly deleted: readonly string[]
  readonly kept: readonly string[]
  readonly reason: string | null
}

interface DeleteAnswer {
  readonly success?: boolean
  readonly error?: string
}

const NOT_DELETED = 'Memory could not delete it.'

/** Null once the memory is gone, else why it is not: the route answers a refusal with 200 and `success: false`. */
async function deleteOne(memoryId: string): Promise<string | null> {
  try {
    const answer = await apiClient.request<DeleteAnswer>(`/api/v1/memory/${memoryId}`, { method: 'DELETE' })
    return answer?.success === false ? answer.error || NOT_DELETED : null
  } catch (error) {
    return error instanceof Error && error.message ? error.message : NOT_DELETED
  }
}

async function deleteEach(memoryIds: readonly string[]): Promise<MemoriesDeleted> {
  const refusals = await Promise.all(memoryIds.map(deleteOne))
  return {
    deleted: memoryIds.filter((_, at) => refusals[at] === null),
    kept: memoryIds.filter((_, at) => refusals[at] !== null),
    reason: refusals.find((refusal) => refusal !== null) ?? null,
  }
}

function sayWhatWasDeleted({ deleted, kept, reason }: MemoriesDeleted): void {
  const asked = deleted.length + kept.length
  if (kept.length > 0) {
    toast.error(asked === 1 ? `The memory was not deleted. ${reason}` : `${kept.length} of ${asked} memories were not deleted. ${reason}`)
    return
  }
  toast.success(asked === 1 ? 'Memory deleted' : `${asked} memories deleted`)
}

/**
 * Deletes memories, one or many, and says once how it went. One that is refused does not stop the others; the answer
 * names the ones still kept.
 */
export function useDeleteMemories() {
  const queryClient = useQueryClient()
  return useMutation<MemoriesDeleted, Error, readonly string[]>({
    mutationFn: deleteEach,
    onSuccess: (outcome) => {
      queryClient.invalidateQueries({ queryKey: memoryQueryKeys.all })
      sayWhatWasDeleted(outcome)
    },
  })
}

/**
 * Consolidate (merge) multiple memories into one.
 */
export function useConsolidateMemories() {
  const queryClient = useQueryClient()

  return useMutation<
    MemoryConsolidateResponse,
    Error,
    { memory_ids: string[]; strategy: 'merge' | 'summarise' }
  >({
    mutationFn: (body) =>
      apiClient.request('/api/v1/memory/consolidate', {
        method: 'POST',
        body: JSON.stringify(body),
      }),
    onSuccess: (data) => {
      queryClient.invalidateQueries({ queryKey: memoryQueryKeys.all })
      // A refusal is answered with 200 and `success: false`.
      if (data.success) toast.success(data.message || 'Memories consolidated')
      else toast.error(data.error || 'Consolidation failed')
    },
    onError: (error) => {
      toast.error(error.message || 'Consolidation failed')
    },
  })
}
