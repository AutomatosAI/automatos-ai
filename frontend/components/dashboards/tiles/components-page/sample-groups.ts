/**
 * PRD-300 US-230 to US-233 — the components page's samples of the three components Wave 2b adds: `List` with and
 * without a total and a limit, its times as a moment, a day and plain text, and its status colours (D22): a word
 * marked bad, one marked as needing attention, one marked good, and one with no colour; `Progress` with a target typed on the
 * tile and one bound to another source, past its target, and one drawn as a ring (14 Dec); `Section` holding a row and a figure; and states 1 to 9 on
 * a `List` (figures kept where a state keeps them) and a `Progress` (the line alone). Neutral sample values. Pure: the
 * clock is given.
 */
import { STATE_TITLES } from '@/lib/dashboards/labels'
import type { ToneEntry } from '@/lib/dashboards/status-tones'
import { hasFigures } from '@/lib/dashboards/tile-state'
import type { FeedData, FeedState, PageComponent, PageMessage } from '@/lib/dashboards/types'

import { AGO, BOARD, SHOP, before, bound, feedState, heading, list, progress, row, sampleMessage, section, stat, type StateFacts } from './sample-parts'
import { STATES, type StateSample } from './sample-states'

const ON_LAST_WEEK = 'on last week'
const NOT_SENT = 'Not sent'
const OVERDUE = 'Overdue'
const WAITING = 'Waiting'
const PAID = 'Paid'
/** The orders list's status colours: three words, one of each tone; "Not sent" has none. */
export const ORDER_TONES: readonly ToneEntry[] = [
  { status: OVERDUE, tone: 'bad' },
  { status: WAITING, tone: 'warn' },
  { status: PAID, tone: 'good' },
]
const DAY_LENGTH = 10

/** The day of `ms` before `now`, as a server writes a day with no time: "2026-12-08". */
function dayBefore(now: Date, ms: number): string {
  return before(now, ms).slice(0, DAY_LENGTH)
}

function orders(now: Date): readonly Record<string, unknown>[] {
  return [
    { title: 'Order 1041 · North shop', second: '12 kg · 3 items', status: OVERDUE, time: before(now, AGO.days(2)) },
    { title: 'Order 1046 · Market stall', second: '6 kg · 2 items', status: WAITING, time: dayBefore(now, AGO.days(1)) },
    { title: 'Order 1051 · Online', second: '2 items', status: NOT_SENT, time: before(now, AGO.hours(3)) },
    { title: 'Order 1052 · Online', status: PAID, time: 'this morning' },
    { title: 'Order 1053 · Online' },
  ]
}

export function listSample(now: Date): PageMessage {
  const tasks = [{ title: 'Check the stock count' }, { title: 'Call the roaster back', second: 'About the delivery' }]
  return sampleMessage('sample_list', ['lists'], [
    row('lists', ['unsent', 'todo']),
    list('unsent', 'Orders not yet sent', 'unsent', 4, ORDER_TONES),
    list('todo', 'Tasks for today', 'todo', 10),
  ], {
    unsent: feedState(now, { status: 'ok', source: SHOP, data: { rows: orders(now), total: 6 } }),
    todo: feedState(now, { status: 'ok', source: BOARD, data: { rows: tasks } }),
  })
}

export function progressSample(now: Date): PageMessage {
  return sampleMessage('sample_progress', ['targets'], [
    row('targets', ['month', 'hours', 'signups']),
    progress('month', 'Orders this month', 'month', 200),
    progress('hours', 'Hours logged this week', 'hours', bound('goal', 'value'), 'hours'),
    { ...progress('signups', 'Sign-ups this month', 'signups', 500), ring: true },
  ], {
    month: feedState(now, { status: 'ok', source: SHOP, data: { value: 164 } }),
    hours: feedState(now, { status: 'ok', source: BOARD, data: { value: 130 } }),
    goal: feedState(now, { status: 'ok', source: BOARD, data: { value: 100 } }),
    signups: feedState(now, { status: 'ok', source: SHOP, data: { value: 320 } }),
  })
}

export function sectionSample(now: Date): PageMessage {
  const ok = (value: number, change: number) => feedState(now, { status: 'ok', source: SHOP, data: { value, change } })
  return sampleMessage('sample_section', ['orders', 'money'], [
    section('orders', 'Orders', ['orders_row']),
    row('orders_row', ['placed', 'returned']),
    stat('placed', 'Orders this week', 'placed', { good: 'up', changeLabel: ON_LAST_WEEK }),
    stat('returned', 'Returns this week', 'returned', { good: 'down', changeLabel: ON_LAST_WEEK }),
    section('money', 'Money', ['takings']),
    stat('takings', 'Sales this week', 'takings', { good: 'up', changeLabel: ON_LAST_WEEK, format: { style: 'currency', currency: 'EUR', digits: 0 } }),
  ], { placed: ok(186, 14), returned: ok(5, 2), takings: ok(8420, 610) })
}

const LIST_DATA: FeedData = { rows: [{ title: 'Order 1041', status: NOT_SENT }, { title: 'Order 1046', status: NOT_SENT }], total: 2 }
const NO_ROWS: FeedData = { rows: [], total: 0 }
const VALUE: FeedData = { value: 164 }

/** A state's facts with `figures` in place of the sample's own, `empty` where it had none to show. */
function withData(facts: Omit<StateFacts, 'source'>, figures: FeedData, empty: FeedData): Omit<StateFacts, 'source'> {
  if (facts.data === null) return facts
  return { ...facts, data: hasFigures(facts.data) ? figures : empty }
}

function groupPair(key: string, title: string): readonly PageComponent[] {
  return [
    heading(`${key}_title`, title),
    row(`${key}_row`, [`${key}_list`, `${key}_progress`]),
    list(`${key}_list`, 'Orders not yet sent', `${key}_list`, 5),
    progress(`${key}_progress`, 'Orders this month', `${key}_progress`, 200),
  ]
}

function groupStatesOf(now: Date, sample: StateSample): readonly (readonly [string, FeedState])[] {
  return [
    [`${sample.key}_list`, feedState(now, { ...withData(sample.chart, LIST_DATA, NO_ROWS), source: sample.source })],
    [`${sample.key}_progress`, feedState(now, { ...withData(sample.stat, VALUE, {}), source: sample.source })],
  ]
}

/** States 1 to 9 on a List and a Progress, as one message. */
export function groupStatesSample(now: Date, surfaceId: string): PageMessage {
  return sampleMessage(
    surfaceId,
    STATES.flatMap((sample) => [`${sample.key}_title`, `${sample.key}_row`]),
    STATES.flatMap((sample, index) => groupPair(sample.key, STATE_TITLES[index])),
    Object.fromEntries(STATES.flatMap((sample) => groupStatesOf(now, sample))),
  )
}
