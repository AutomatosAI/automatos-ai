/**
 * PRD-307 §10.1 — what the person typed on the spending limit's card, apart from what was read, as pure functions.
 * An empty box is "no limit". Nothing is sent while an amount does not read as one.
 */
import type { BudgetChange, WorkspaceBudget } from './budget-api'

/** What was typed; a field left out is as read. */
export interface BudgetEdits {
  readonly daily?: string
  readonly monthly?: string
  readonly hardStop?: boolean
}

export const NO_EDITS: BudgetEdits = {}

const AMOUNT = /^\d+(\.\d{1,2})?$/
const MAX_LIMIT_USD = 1_000_000

/** The amount typed: null for an empty box, undefined when it is not an amount a limit can be. */
export function amountOf(text: string): number | null | undefined {
  const typed = text.trim()
  if (typed === '') return null
  const amount = AMOUNT.test(typed) ? Number(typed) : Number.NaN
  return amount > 0 && amount <= MAX_LIMIT_USD ? amount : undefined
}

function textOf(limit: number | null): string {
  return limit === null ? '' : String(limit)
}

export interface BudgetForm {
  readonly daily: string
  readonly monthly: string
  readonly hardStop: boolean
  /** A box holds something, so what happens at the limit is a question. */
  readonly hasLimit: boolean
  /** The daily limit is above the monthly one, which is then reached first. */
  readonly monthlyFirst: boolean
  readonly dirty: boolean
  /** The limits to save; null while an amount does not read. */
  readonly change: BudgetChange | null
}

function isChanged(budget: WorkspaceBudget, change: BudgetChange): boolean {
  const amounts = change.daily_limit_usd !== budget.daily_limit_usd || change.monthly_limit_usd !== budget.monthly_limit_usd
  const hasLimit = change.daily_limit_usd !== null || change.monthly_limit_usd !== null
  return amounts || (hasLimit && change.hard_stop !== budget.hard_stop)
}

/** The form as it stands: what was read with what was typed over it. */
export function budgetForm(budget: WorkspaceBudget, edits: BudgetEdits): BudgetForm {
  const daily = edits.daily ?? textOf(budget.daily_limit_usd)
  const monthly = edits.monthly ?? textOf(budget.monthly_limit_usd)
  const hardStop = edits.hardStop ?? budget.hard_stop
  const [dailyUsd, monthlyUsd] = [amountOf(daily), amountOf(monthly)]
  const change = dailyUsd === undefined || monthlyUsd === undefined
    ? null
    : { daily_limit_usd: dailyUsd, monthly_limit_usd: monthlyUsd, hard_stop: hardStop }
  return {
    daily, monthly, hardStop, change,
    hasLimit: daily.trim() !== '' || monthly.trim() !== '',
    monthlyFirst: (dailyUsd ?? 0) > (monthlyUsd ?? Number.POSITIVE_INFINITY),
    dirty: change === null || isChanged(budget, change),
  }
}
