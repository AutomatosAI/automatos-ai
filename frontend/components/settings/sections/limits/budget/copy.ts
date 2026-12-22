/**
 * PRD-307 §10.1, §10.2 — the words of the workspace's spending limit, on Settings → Limits.
 */
import { dollars } from '../copy'

export const BUDGET_TITLE = 'This workspace'
export const BUDGET_LINE = 'The most this workspace may spend on models. It counts calls on your own provider keys too.'
export const BUDGET_PART_LABEL = 'This workspace’s spending limit'
/** What keeps working while the limits could not be read. */
export const BUDGET_FAILED_DETAIL = 'A limit already set stays as it is.'

export const DAILY_LABEL = 'Daily limit'
export const DAILY_HELP = 'The most to spend in one UTC day. Leave it empty for no daily limit.'
export const MONTHLY_LABEL = 'Monthly limit'
export const MONTHLY_HELP = 'The most to spend in one UTC calendar month. Leave it empty for no monthly limit.'

/** The daily limit is above the monthly one: allowed, and worth knowing. */
export const MONTHLY_FIRST = 'The daily limit is above the monthly limit, so the monthly limit will be reached first.'

export const AT_LIMIT_LABEL = 'At the limit'
export const STOP_WORK = 'Stop work'
export const ONLY_WARN = 'Only warn'
export const STOP_HELP =
  'Auto and your agents stop everywhere: chat, tickets, Missions, Playbooks, heartbeats and connected apps. '
  + 'Tickets, Missions and Playbooks that stop start again when the limit resets or is raised. '
  + 'One that had already changed something, or that a limit stops twice, waits for a person to decide. '
  + 'Document search and indexing, images and audio go on, and count towards the limit.'
export const WARN_HELP = 'Work goes on. Owners and admins are told, and nothing stops.'

export const WHO_IS_TOLD = 'Owners and admins are told as spend reaches each share of a limit, and when it is reached.'
export const NOT_AN_AMOUNT = 'A limit is an amount in dollars above 0 and up to 1,000,000, with at most two decimals. Leave the box empty for no limit.'

export type PeriodName = 'day' | 'month'

export const METER_NAMES: Readonly<Record<PeriodName, string>> = {
  day: 'Spend today against the daily limit',
  month: 'Spend this month against the monthly limit',
}
export const SPENT_LABELS: Readonly<Record<PeriodName, string>> = { day: 'Spent today', month: 'Spent this month' }

export const NEAR_LINE = 'Close to the limit.'
export const REACHED_STOPS = 'The limit is reached. Auto and your agents have stopped.'
export const REACHED_WARNS = 'The limit is reached. It only warns, so work goes on.'

export function appliesLine(seconds: number): string {
  return `A change here reaches every running part of Automatos within ${seconds} seconds.`
}

/** "2 calls this month have no known price, so they are not in these figures." */
export function unpricedLine(count: number): string {
  return count === 1
    ? '1 call this month has no known price, so it is not in these figures.'
    : `${count} calls this month have no known price, so they are not in these figures.`
}

const RESET_FORMAT = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'UTC', day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
})

/** "Resets 23 Dec 2026, 00:00 UTC." */
export function resetsLine(resetsAt: string): string {
  return `Resets ${RESET_FORMAT.format(new Date(resetsAt))} UTC.`
}

/** A limit as a reader sees it: "$25.00 a day", or null when there is none. */
export function limitText(limit: number | null, period: PeriodName): string | null {
  return limit === null ? null : `${dollars(limit)} a ${period}`
}
