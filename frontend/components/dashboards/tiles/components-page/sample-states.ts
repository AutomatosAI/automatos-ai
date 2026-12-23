/**
 * PRD-300 §5.8, §5.14 (US-218) — the components page's tile states on a `Stat` and a `Chart`. States 1 to 9 come
 * from the feed: one message holds each, a heading over a row of the two tiles, with the feed states the server
 * would answer. Where a state keeps figures, the chart keeps them and the figure has none, so both forms show.
 * States 10 and 12 are working tiles the page marks (refreshing; changed and selected). Pure: the clock is given.
 */
import { BACKGROUND_PAUSED, STATE_TITLES } from '@/lib/dashboards/labels'
import type { FeedSource, FeedState, PageComponent, PageMessage } from '@/lib/dashboards/types'

import { AGO, HELPDESK, PAYMENTS, SHOP, SPEND, chart, feedState, heading, points, row, sampleMessage, stat, type StateFacts } from './sample-parts'

const ON_LAST_WEEK = 'on last week'
const FIGURE = { value: 186, change: 14 }
const POINTS = { points: points([26, 22, 28, 33, 14, 11, 38], 'Day ') }
const REFUSED = 'Payments refused the request.'

export interface StateSample {
  readonly key: string
  readonly source: FeedSource
  /** The facts of the figure's feed, and of the chart's. */
  readonly stat: Omit<StateFacts, 'source'>
  readonly chart: Omit<StateFacts, 'source'>
}

const ok = { status: 'ok', data: FIGURE } as const

/** States 1 to 9, in order: the figure's facts drop their figures, the chart's keep them where a state does. */
export const STATES: readonly StateSample[] = [
  { key: 'working', source: SHOP, stat: ok, chart: { status: 'ok', data: POINTS } },
  { key: 'pending', source: SHOP, stat: { status: 'pending', data: null, fetched: null }, chart: { status: 'pending', data: null, fetched: null } },
  { key: 'nothing', source: SHOP, stat: { status: 'ok', data: {} }, chart: { status: 'ok', data: { points: [] } } },
  { key: 'partial', source: SHOP, stat: { status: 'partial', data: FIGURE }, chart: { status: 'partial', data: POINTS } },
  { key: 'stale', source: SHOP, stat: { status: 'stale', data: FIGURE, fetched: AGO.days(3) }, chart: { status: 'stale', data: POINTS, fetched: AGO.days(3) } },
  {
    key: 'failed',
    source: PAYMENTS,
    stat: { status: 'failed', data: null, fetched: null, tried: AGO.minutes(20), error: REFUSED },
    chart: { status: 'failed', data: POINTS, fetched: AGO.days(4), tried: AGO.minutes(20), error: REFUSED },
  },
  {
    key: 'connect',
    source: HELPDESK,
    stat: { status: 'not_connected', data: null, fetched: null },
    chart: { status: 'not_connected', data: POINTS, fetched: AGO.days(2) },
  },
  {
    key: 'paused',
    source: SHOP,
    stat: { status: 'unavailable', data: null, fetched: null },
    chart: { status: 'unavailable', data: POINTS, fetched: AGO.days(1), error: BACKGROUND_PAUSED },
  },
  { key: 'hidden', source: SPEND, stat: { status: 'not_yours', data: null }, chart: { status: 'not_yours', data: null } },
]

function pair(key: string, title: string): readonly PageComponent[] {
  return [
    heading(`${key}_title`, title),
    row(`${key}_row`, [`${key}_stat`, `${key}_chart`]),
    stat(`${key}_stat`, 'Orders this week', `${key}_stat`, { good: 'up', changeLabel: ON_LAST_WEEK }),
    chart(`${key}_chart`, 'Orders by day', 'bar', `${key}_chart`),
  ]
}

function statesOf(now: Date, sample: StateSample): readonly (readonly [string, FeedState])[] {
  return [
    [`${sample.key}_stat`, feedState(now, { ...sample.stat, source: sample.source })],
    [`${sample.key}_chart`, feedState(now, { ...sample.chart, source: sample.source })],
  ]
}

/** States 1 to 9 from the feed, as one message: drawn once for a manager and once for anyone else. */
export function feedStatesSample(now: Date, surfaceId: string): PageMessage {
  return sampleMessage(
    surfaceId,
    STATES.flatMap((sample) => [`${sample.key}_title`, `${sample.key}_row`]),
    STATES.flatMap((sample, index) => pair(sample.key, STATE_TITLES[index])),
    Object.fromEntries(STATES.flatMap((sample) => statesOf(now, sample))),
  )
}

/** A working Stat and Chart, for a state the page gives: refreshing (10), or changed and selected (12). */
export function pageStateSample(now: Date, key: string, title: string): PageMessage {
  const working = STATES[0]
  return sampleMessage(`sample_${key}`, [`${key}_title`, `${key}_row`], pair(key, title), {
    [`${key}_stat`]: feedState(now, { ...working.stat, source: working.source, fetched: AGO.hours(1) }),
    [`${key}_chart`]: feedState(now, { ...working.chart, source: working.source, fetched: AGO.hours(1) }),
  })
}

/** The ids of a page-state sample's two tiles. */
export function pageStateTiles(key: string): { readonly stat: string; readonly chart: string } {
  return { stat: `${key}_stat`, chart: `${key}_chart` }
}
