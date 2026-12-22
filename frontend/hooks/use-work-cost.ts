/**
 * What the workspace's work cost and what came of it (PRD-307 Wave 3): GET /api/kpi/roi-summary.
 * A failed read stays an error, so the page can say so; it is never turned into zeros.
 */
import { useQuery } from '@tanstack/react-query'

import { apiClient, getAdminWorkspaceOverride } from '@/lib/api-client'

export type WorkOutcome = 'finished' | 'failed' | 'stopped' | 'open' | 'other'

/** One kind of finished work. Work a subscription paid for has no dollar figure and is not in the average. */
export interface FinishedWorkCost {
  finished: number
  finished_on_plan: number
  ended_cost_usd: number
  cost_per_finished_usd: number | null
}

export interface WorkSpend {
  outcome: WorkOutcome
  /** Null for "other": chats and check-ins are not counted as pieces of work. */
  pieces: number | null
  cost_usd: number
  tokens: number
  plan_tokens: number
}

export interface PlaybookCost {
  recipe_id: number
  name: string
  runs: number
  success_runs: number
  failed_runs: number
  plan_runs: number
  total_cost_usd: number
  cost_per_success_usd: number | null
  failed_cost_usd: number
  failed_plan_runs: number
  tokens: number
}

export interface WorkCostData {
  period: string
  total_cost_usd: number
  tasks: FinishedWorkCost
  missions: FinishedWorkCost
  playbook_runs: FinishedWorkCost
  failed_cost_usd: number
  failed_tokens: number
  /** The failed work's share of all spend; null when nothing was paid. */
  wasted_spend_pct: number | null
  outcomes: WorkSpend[]
  /** The costliest ones; `playbooks_total` says how many there are. */
  playbooks: PlaybookCost[]
  playbooks_total: number
}

const DAY = 1
const WEEK = 7
const MONTH = 30
const STALE_MS = 60_000

/** The period the KPI routes take, for the page's range in days. */
export function workCostPeriod(days: number): string {
  if (days <= DAY) return '1d'
  if (days <= WEEK) return '7d'
  return days <= MONTH ? '30d' : '90d'
}

/** Under the page's own key, so its Refresh reads this again and an admin's workspace switch keeps answers apart. */
export const workCostKey = (period: string) =>
  ['unified-analytics', getAdminWorkspaceOverride() || 'own', 'work-cost', period] as const

export function useWorkCost(days: number) {
  const period = workCostPeriod(days)
  return useQuery<WorkCostData>({
    queryKey: workCostKey(period),
    queryFn: () => apiClient.request<WorkCostData>(`/api/kpi/roi-summary?period=${period}`),
    staleTime: STALE_MS,
  })
}
