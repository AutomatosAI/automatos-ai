/**
 * PRD-307 §4.1 — the workspace's spending limit, through apiClient (`GET` and `PUT
 * /api/workspaces/current/budget`). Any member reads it. Owners and admins change it, with a fresh sign-in.
 */
import { apiClient } from '@/lib/api-client'

export const BUDGET_PATH = '/api/workspaces/current/budget'

/** What is spent in this UTC day or month. */
export interface BudgetPeriod {
  readonly key: string
  readonly starts_at: string
  readonly resets_at: string
  readonly spent_usd: number
  /** The share of the limit used, past 100 when over; null without a limit. */
  readonly utilization_pct: number | null
  /** Calls whose price is not known: counted, never in `spent_usd`. */
  readonly unpriced_calls_count: number
}

export interface WorkspaceBudget {
  /** Null: no limit. */
  readonly daily_limit_usd: number | null
  readonly monthly_limit_usd: number | null
  /** True stops work at the limit; false only warns. */
  readonly hard_stop: boolean
  readonly day: BudgetPeriod
  readonly month: BudgetPeriod
  /** How long until every process follows a change. */
  readonly applies_within_seconds: number
}

/** The limits as they are to be; both null removes the limit. */
export type BudgetChange = Pick<WorkspaceBudget, 'daily_limit_usd' | 'monthly_limit_usd' | 'hard_stop'>

export function readBudget(): Promise<WorkspaceBudget> {
  return apiClient.get<WorkspaceBudget>(BUDGET_PATH)
}

/** Saves the limits; answers them as the read does. */
export function saveBudget(change: BudgetChange): Promise<WorkspaceBudget> {
  return apiClient.put<WorkspaceBudget>(BUDGET_PATH, change)
}
