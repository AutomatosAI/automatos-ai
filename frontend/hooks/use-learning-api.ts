/**
 * Learning API hooks
 * Provides React Query integration for learning endpoints
 */

import { useQuery } from '@tanstack/react-query'
import { apiClient } from "@/lib/api-client"

// Query keys for React Query
export const learningQueryKeys = {
  selfLearningHealth: ['learning', 'self-learning-health'] as const,
}

// PRD-263 US-021, US-058: the sections of GET /api/harness/self-learning; one that
// failed to load on the backend is named in `unavailable`.
export type SelfLearningSection = 'harness' | 'signals' | 'ledger'

// PRD-263 US-021: shape of GET /api/harness/self-learning. Counts, coverage and
// mode only (any workspace member reads it; never grant text). A figure the
// backend does not have is null, never 0, and the tile shows it as "—".
export interface SelfLearningHealthData {
  workspace_id: string
  /** HARNESS status from the latest run: completed, running, failed, disabled, dormant_insufficient_agents or scheduled_not_run_yet. */
  status: string | null
  iteration_count: number | null
  /** Judged agents over active agents, 0..1, on a completed run. */
  coverage: number | null
  insufficient_data: number | null
  watch: number | null
  regression: number | null
  /** The workspace's HARNESS mode: report_only, propose or disabled. */
  mode: string | null
  /** This workspace's production tool calls over the last 7 days. */
  signals_7d: number | null
  /** PRD-263 US-058: HARNESS's proposals (its Approvals cards) waiting for the owner's click. */
  pending: number | null
  /** Proposals the owner approved and HARNESS applied. */
  applied: number | null
  /** Proposals the owner declined. */
  denied: number | null
  /** Proposals whose card lapsed before a click. */
  expired: number | null
  unavailable: SelfLearningSection[]
}

// ============= QUERY HOOKS =============

// Get self-learning health for the Command Center tile (the latest HARNESS run's
// status, coverage and verdict counts, the workspace's mode, its 7-day production
// tool calls, and its HARNESS proposals' counts). Uses the generic request path — the endpoint is
// workspace-scoped server-side via the auth context.
export function useSelfLearningHealth() {
  return useQuery<SelfLearningHealthData>({
    queryKey: learningQueryKeys.selfLearningHealth,
    queryFn: () => apiClient.request<SelfLearningHealthData>('/api/harness/self-learning'),
    refetchInterval: 60000,
    staleTime: 30000,
  })
}
