/**
 * PRD-292 §4.9 (US-207, D8) — the Command Center's period. It lives in the address (`?period=1d|7d|30d|90d`), so it
 * survives a reload and a shared link; the default (`1d`) leaves the parameter out. It changes what Summary and
 * Activity show, so the select is drawn on those two sections only (`periodShownOn`). A number card that keeps a
 * window of its own says so under its number (`periodWindowLabel` names the period's window the same way).
 */
import type { CommandCenterSection } from './sections'

/** The periods the activity API accepts, shortest first. */
export const COMMAND_CENTER_PERIODS = ['1d', '7d', '30d', '90d'] as const

export type CommandCenterPeriod = (typeof COMMAND_CENTER_PERIODS)[number]

/** The period a page opens on, and the one an address without `?period=` (or with an unknown one) shows. */
export const DEFAULT_PERIOD: CommandCenterPeriod = '1d'

/** The query parameter the period is kept in. */
export const PERIOD_PARAM = 'period'

/** The sections whose content the period changes: the only ones that draw the select. */
const SECTIONS_THE_PERIOD_CHANGES: readonly CommandCenterSection[] = ['summary', 'activity']

/** How a number card names the period's window under its number. */
const PERIOD_WINDOW_LABELS: Readonly<Record<CommandCenterPeriod, string>> = Object.freeze({
  '1d': '24h',
  '7d': '7d',
  '30d': '30d',
  '90d': '90d',
})

/** The period's length in days, for the reads that take days. */
const PERIOD_DAYS: Readonly<Record<CommandCenterPeriod, number>> = Object.freeze({
  '1d': 1,
  '7d': 7,
  '30d': 30,
  '90d': 90,
})

export function isCommandCenterPeriod(value: string | null | undefined): value is CommandCenterPeriod {
  return value != null && (COMMAND_CENTER_PERIODS as readonly string[]).includes(value)
}

/** The period an address's `?period=` names; missing or unknown → the default. */
export function periodFromParam(value: string | null | undefined): CommandCenterPeriod {
  return isCommandCenterPeriod(value) ? value : DEFAULT_PERIOD
}

/** Whether the period select is drawn on `section` (Summary and Activity: the sections it changes). */
export function periodShownOn(section: CommandCenterSection): boolean {
  return SECTIONS_THE_PERIOD_CHANGES.includes(section)
}

/** The period's window as a number card says it: "24h", "7d", "30d", "90d". */
export function periodWindowLabel(period: CommandCenterPeriod): string {
  return PERIOD_WINDOW_LABELS[period]
}

/** The period's length in days. */
export function periodDays(period: CommandCenterPeriod): number {
  return PERIOD_DAYS[period]
}

/**
 * The same address with `next` as its period: every other parameter kept, `period` set, and left out for the
 * default so the plain address stays plain.
 */
export function periodHref(
  pathname: string,
  params: Pick<URLSearchParams, 'toString'> | null | undefined,
  next: CommandCenterPeriod,
): string {
  const query = new URLSearchParams(params?.toString() ?? '')
  if (next === DEFAULT_PERIOD) query.delete(PERIOD_PARAM)
  else query.set(PERIOD_PARAM, next)
  const rest = query.toString()
  return rest ? `${pathname}?${rest}` : pathname
}
