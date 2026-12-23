/**
 * PRD-291 §4.3 (US-104) — the numbers the Activity tab's Summary, Tasks and Usage show, read from
 * `GET /api/agents/{id}/performance` (the read the old Details popup used).
 *
 * Only measured fields are read, and since PRD-291 Wave 3 (D22) the route answers nothing else: the fixed
 * uptime, memory and CPU numbers it used to carry are gone. "Tasks done" is `completed_tasks`, as Details
 * showed it.
 */
import { NO_VALUE } from './activity-copy'

export interface PerformanceNumbers {
  /** Percent, 0 to 100; null while the agent has run nothing (the route then answers 0). */
  readonly successRate: number | null
  readonly tasksDone: number | null
  /** Seconds; null while the agent has run nothing. */
  readonly averageResponseSeconds: number | null
  readonly completed: number | null
  readonly failed: number | null
  readonly totalTokens: number | null
  /** US dollars. */
  readonly totalCost: number | null
  readonly averageTokensPerTask: number | null
  readonly totalRequests: number | null
}

/** Numbers are shown in one fixed locale, so a count reads the same for everyone ("1,284"). */
const NUMBER_LOCALE = 'en-GB'
const THOUSAND = 1_000
const MILLION = 1_000_000
const PERCENT_DIGITS = 1
const SECONDS_DIGITS = 1
const COMPACT_DIGITS = 1
const COST_DIGITS = 2

function numberOf(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function positiveNumberOf(value: unknown): number | null {
  const n = numberOf(value)
  return n !== null && n > 0 ? n : null
}

function recordOf(raw: unknown): Readonly<Record<string, unknown>> {
  return raw !== null && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
}

/** The measured numbers of a performance answer; a field that is missing or not a number reads as null. */
export function readPerformance(raw: unknown): PerformanceNumbers {
  const body = recordOf(raw)
  const ranNothing = numberOf(body.total_tasks) === 0
  return {
    successRate: ranNothing ? null : numberOf(body.success_rate),
    tasksDone: numberOf(body.completed_tasks),
    averageResponseSeconds: ranNothing ? null : positiveNumberOf(body.average_response_time),
    completed: numberOf(body.completed_tasks),
    failed: numberOf(body.failed_tasks),
    totalTokens: numberOf(body.total_tokens_used),
    totalCost: numberOf(body.total_cost),
    averageTokensPerTask: ranNothing ? null : positiveNumberOf(body.average_tokens_per_task),
    totalRequests: numberOf(body.total_requests),
  }
}

function fixed(value: number, digits: number): string {
  return value.toLocaleString(NUMBER_LOCALE, { minimumFractionDigits: 0, maximumFractionDigits: digits })
}

export function formatPercent(value: number | null): string {
  return value === null ? NO_VALUE : `${fixed(value, PERCENT_DIGITS)}%`
}

export function formatCount(value: number | null): string {
  return value === null ? NO_VALUE : fixed(Math.round(value), 0)
}

export function formatSeconds(value: number | null): string {
  return value === null ? NO_VALUE : `${fixed(value, SECONDS_DIGITS)} s`
}

/** Tokens in a few characters: 4.1M, 12.3k, 950. */
export function formatCompact(value: number | null): string {
  if (value === null) return NO_VALUE
  if (Math.abs(value) >= MILLION) return `${fixed(value / MILLION, COMPACT_DIGITS)}M`
  if (Math.abs(value) >= THOUSAND) return `${fixed(value / THOUSAND, COMPACT_DIGITS)}k`
  return formatCount(value)
}

export function formatCost(value: number | null): string {
  if (value === null) return NO_VALUE
  return `$${value.toLocaleString(NUMBER_LOCALE, { minimumFractionDigits: COST_DIGITS, maximumFractionDigits: COST_DIGITS })}`
}
