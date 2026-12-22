/**
 * How "What the work cost" writes its figures (PRD-307 Wave 3). A figure that does not exist is a dash with the
 * reason beside it, never $0: nothing finished, or a subscription paid and there is no dollar figure.
 */
import type { FinishedWorkCost, PlaybookCost, WorkCostData, WorkOutcome, WorkSpend } from '@/hooks/use-work-cost'

export const NO_FIGURE = '—'
export const ON_PLAN = 'plan'

const ONE_CENT = 0.01
const ONE_DOLLAR = 1
const SMALLEST_AVERAGE = 0.0001
const ONE_PERCENT = 1
const MILLION = 1_000_000
const THOUSAND = 1_000
const LOCALE = 'en-US'
const USD = { style: 'currency', currency: 'USD' } as const
const MONEY = new Intl.NumberFormat(LOCALE, USD)
const SMALL_MONEY = new Intl.NumberFormat(LOCALE, { ...USD, maximumFractionDigits: 4 })

/** An amount spent: "$6.85". One below a cent is "<$0.01", so a real cost never reads as nothing. */
export function spentText(usd: number): string {
  return usd > 0 && usd < ONE_CENT ? '<$0.01' : MONEY.format(usd)
}

/** The cost of one piece of work: "$1.20", and "$0.0042" below a dollar; a dash when there is no average. */
export function eachText(usd: number | null): string {
  if (usd === null) return NO_FIGURE
  if (usd > 0 && usd < SMALLEST_AVERAGE) return '<$0.0001'
  return (usd < ONE_DOLLAR ? SMALL_MONEY : MONEY).format(usd)
}

export function tokensText(tokens: number): string {
  if (tokens >= MILLION) return `${(tokens / MILLION).toFixed(1)}M`
  return tokens >= THOUSAND ? `${(tokens / THOUSAND).toFixed(1)}K` : String(tokens)
}

/** What stands under the cost of one finished piece: how many finished, and why there is no figure or it is $0. */
export function finishedNote(work: FinishedWorkCost): string {
  const { finished, finished_on_plan: onPlan, cost_per_finished_usd: each } = work
  if (finished === 0) return 'None finished'
  if (onPlan === finished) return `${finished} finished, all on a subscription`
  const counted = onPlan > 0 ? `${finished} finished, ${onPlan} of them on a subscription` : `${finished} finished`
  return each === 0 ? `${counted}. Free models, or no known price` : counted
}

/** What stands under the spend on failed work. */
export function failedNote(cost: WorkCostData): string {
  if (cost.failed_tokens === 0) return 'Nothing failed'
  if (cost.failed_cost_usd === 0) return `${tokensText(cost.failed_tokens)} tokens, with no dollar cost`
  const share = cost.wasted_spend_pct ?? 0
  return share < ONE_PERCENT ? 'Under 1% of all spend' : `${share.toFixed(0)}% of all spend`
}

export const OUTCOME_LABELS: Record<WorkOutcome, string> = {
  finished: 'Finished',
  failed: 'Failed',
  stopped: 'Cancelled or closed',
  open: 'Still open, or waiting for a review',
  other: 'Everything else: chats, check-ins, sessions, planning Missions and deleted work',
}

/** An outcome's cost, or "plan" when a subscription paid for all of it. */
export function outcomeCostText(line: WorkSpend): string {
  return line.cost_usd === 0 && line.plan_tokens > 0 ? ON_PLAN : spentText(line.cost_usd)
}

/** A Playbook's cost, or "plan" when every run was on a subscription. */
export function playbookCostText(line: PlaybookCost): string {
  return line.plan_runs === line.runs ? ON_PLAN : spentText(line.total_cost_usd)
}

/** What a Playbook's failed runs cost, or "plan" when a subscription paid for every one of them. */
export function playbookFailedText(line: PlaybookCost): string {
  const allOnPlan = line.failed_runs > 0 && line.failed_plan_runs === line.failed_runs
  return allOnPlan ? ON_PLAN : spentText(line.failed_cost_usd)
}

export function usedAPlan(cost: WorkCostData): boolean {
  return cost.outcomes.some((line) => line.plan_tokens > 0)
}

export function usedNothing(cost: WorkCostData): boolean {
  return cost.outcomes.every((line) => line.tokens === 0 && line.cost_usd === 0)
}
