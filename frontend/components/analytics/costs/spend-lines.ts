/**
 * PRD-315 6.6: what each closed block of LLM & Costs says in one line: "$42.10 on 6 models". The figures are the sum
 * of the block's own rows, so opening it shows the same total.
 */
import { periodWords } from '@/hooks/unified-analytics/shared'
import { formatCount, formatMoney, formatPercent } from '@/lib/analytics-figures'
import { shortenModelName } from '@/lib/analytics-usage'
import type { ModelRoute } from '@/components/models/model-types'
import type { WorkCostData } from '@/hooks/use-work-cost'
import { usedNothing } from '@/lib/work-cost'
import type { CostData, Projection } from './cost-data'

export const NO_CALLS = 'No calls in this period'
export const NO_WORK = 'No work used a model in this period'
export const READING = 'Loading…'
export const NOT_READ = 'Did not load. Open it to try again.'
export const PICK_MODELS = 'Pick up to 4 models to set side by side'

interface Spent {
  readonly cost: number
  readonly tokens: number
}

const RATE_DECIMALS = 1
const PERCENT = 100

function totalOf(rows: readonly Spent[]): Spent {
  return rows.reduce<Spent>((sum, row) => ({ cost: sum.cost + row.cost, tokens: sum.tokens + row.tokens }), { cost: 0, tokens: 0 })
}

function counted(count: number, noun: string): string {
  return `${count.toLocaleString()} ${noun}${count === 1 ? '' : 's'}`
}

/** The money, or the tokens where a plan or a free tier paid: "$0.00" would read as if nothing had run. */
function spent({ cost, tokens }: Spent): string {
  return cost > 0 || tokens === 0 ? formatMoney(cost) : `${formatCount(tokens)} tokens`
}

/** "$42.10 in the last 30 days": the total the server counts for the page's period. */
export function totalLine({ totalCost: cost, totalTokens: tokens }: CostData['summary'], days: number): string {
  return `${spent({ cost, tokens })} in the ${periodWords(days)}`
}

/** "$6.85 in all, $0.40 of it on work that failed". */
export function workLine(work: WorkCostData): string {
  if (usedNothing(work)) return NO_WORK
  const { tokens } = totalOf(work.outcomes.map((line) => ({ cost: line.cost_usd, tokens: line.tokens })))
  const all = `${spent({ cost: work.total_cost_usd, tokens })} in all`
  return work.failed_cost_usd > 0 ? `${all}, ${formatMoney(work.failed_cost_usd)} of it on work that failed` : all
}

/** "$42.10 on 3 providers". */
export function spendLine(rows: readonly Spent[], noun: string): string {
  return rows.length === 0 ? NO_CALLS : `${spent(totalOf(rows))} on ${counted(rows.length, noun)}`
}

/** "$42.10 and 18.2M tokens on 6 models": a model called through two providers is one model. */
export function modelsLine(models: CostData['byModel']): string {
  if (models.length === 0) return NO_CALLS
  const { cost, tokens } = totalOf(models.map((model) => ({ cost: model.totalCost, tokens: model.inputTokens + model.outputTokens })))
  const names = new Set(models.map((model) => model.model))
  return `${formatMoney(cost)} and ${formatCount(tokens)} tokens on ${counted(names.size, 'model')}`
}

/** "$14.90 a month at this rate, down 71.5% on the period before". */
export function projectionLine(projection: Projection): string {
  const change = projection.change_percent
  const rate = `${formatMoney(projection.projected_monthly)} a month at this rate`
  if (change === null || change === undefined || change === 0) return rate
  return `${rate}, ${change > 0 ? 'up' : 'down'} ${Math.abs(change).toFixed(RATE_DECIMALS)}% on the period before`
}

/** The models being compared, by their short names; what the block is for until there are some. */
export function comparisonLine(routes: readonly ModelRoute[]): string {
  return routes.length === 0 ? PICK_MODELS : routes.map((route) => shortenModelName(route.model_id)).join(', ')
}

interface Balance {
  readonly total_credits?: number | null
  readonly total_usage?: number | null
}

/** "$12.34 left now, 41% used". A key with no prepaid credits has no balance: then what it used this month. */
export function balanceLine(balance: Balance, usedThisMonth: number | undefined): string {
  const credits = balance.total_credits ?? 0
  const used = balance.total_usage ?? 0
  if (credits > 0) return `${formatMoney(credits - used)} left now, ${formatPercent((used / credits) * PERCENT)} used`
  return usedThisMonth === undefined ? 'No prepaid credits on this key' : `${formatMoney(usedThisMonth)} used this month`
}
