/** The answer of `GET /api/workspaces/current/budget`, as orchestrator/services/budgets/settings.py `view` gives it. */
import type { BudgetPeriod, WorkspaceBudget } from '../budget-api'

interface Overrides extends Partial<Pick<WorkspaceBudget, 'daily_limit_usd' | 'monthly_limit_usd' | 'hard_stop'>> {
  readonly today?: number
  readonly thisMonth?: number
  readonly unpriced?: number
}

function period(key: string, resetsAt: string, spent: number, limit: number | null, unpriced: number): BudgetPeriod {
  return {
    key, starts_at: '2026-12-01T00:00:00+00:00', resets_at: resetsAt, spent_usd: spent,
    utilization_pct: limit === null ? null : Math.round((spent / limit) * 1000) / 10, unpriced_calls_count: unpriced,
  }
}

export function budget(overrides: Overrides = {}): WorkspaceBudget {
  const { daily_limit_usd = null, monthly_limit_usd = null, hard_stop = true, today = 5, thisMonth = 40, unpriced = 0 } = overrides
  return {
    daily_limit_usd, monthly_limit_usd, hard_stop,
    day: period('2026-12-22', '2026-12-23T00:00:00+00:00', today, daily_limit_usd, 0),
    month: period('2026-12', '2027-01-01T00:00:00+00:00', thisMonth, monthly_limit_usd, unpriced),
    applies_within_seconds: 30,
  }
}
