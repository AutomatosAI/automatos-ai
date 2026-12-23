/**
 * PRD-300 §5.14 (US-218) — the components page's sample of every component a dashboard may hold: `Stat` in its four
 * change lines and with its trend line (14 Dec), `Chart` in its four kinds, `Table` with and without a total, `Heading` and `Text`, and `Columns` of
 * two, three and four. One message for each section, each with the data model the page builds itself. Neutral sample
 * values. Pure: the clock is given.
 */
import { columnsOf } from '@/lib/dashboards/labels'
import type { PageMessage } from '@/lib/dashboards/types'

import { BOARD, SHOP, bound, chart, feedState, heading, paragraph, points, row, sampleMessage, stat, table } from './sample-parts'

const ON_LAST_WEEK = 'on last week'
/** Twelve weeks of a figure's course, the last this week's (14 Dec 2026: a Stat's trend line). */
const VISITS_TREND = [820, 860, 790, 910, 980, 950, 1010, 1080, 1030, 1120, 1144, 1240]
const MONEY = { style: 'currency', currency: 'EUR', digits: 0 } as const

export function statSample(now: Date): PageMessage {
  const ok = (value: number, change?: number) =>
    feedState(now, { status: 'ok', source: SHOP, data: change === undefined ? { value } : { value, change } })
  return sampleMessage('sample_stat', ['stats', 'visits'], [
    row('stats', ['sales', 'returns', 'waiting', 'made']),
    { ...stat('visits', 'Shop visits this week', 'visits', { good: 'up', changeLabel: ON_LAST_WEEK }), trend: bound('visits', 'trend'), width: 'half' },
    stat('sales', 'Orders this week', 'sales', { good: 'up', changeLabel: ON_LAST_WEEK }),
    stat('returns', 'Returns this week', 'returns', { good: 'down', changeLabel: ON_LAST_WEEK }),
    stat('waiting', 'Tasks waiting', 'waiting', { withChange: false }),
    stat('made', 'Deliverables made', 'made', { good: 'none', changeLabel: ON_LAST_WEEK }),
  ], {
    sales: ok(186, 14),
    returns: ok(5, 2),
    waiting: feedState(now, { status: 'ok', source: BOARD, data: { value: 3 } }),
    made: feedState(now, { status: 'ok', source: BOARD, data: { value: 12, change: -3 } }),
    visits: feedState(now, { status: 'ok', source: SHOP, data: { value: 1240, change: 96, trend: points(VISITS_TREND, 'Week ') } }),
  })
}

export function chartSample(now: Date): PageMessage {
  const ok = (values: readonly number[], prefix = 'Day ') =>
    feedState(now, { status: 'ok', source: SHOP, data: { points: points(values, prefix) } })
  const parts = ['Coffee', 'Tea', 'Cups', 'Gift boxes', 'Filters', 'Mugs', 'Spoons']
  return sampleMessage('sample_chart', ['first', 'second'], [
    row('first', ['by_day', 'two_weeks']),
    row('second', ['area_week', 'by_product']),
    chart('by_day', 'Orders by day', 'bar', 'by_day'),
    chart('two_weeks', 'Sales, this week against last', 'line', 'two_weeks', [
      { label: 'Last week', points: points([30, 34, 28, 40, 38, 44, 41], 'Day ') },
    ]),
    chart('area_week', 'Sales by day, this week', 'area', 'area_week'),
    { ...chart('by_product', 'Sales this week, by product', 'parts', 'by_product'), format: MONEY },
  ], {
    by_day: ok([26, 22, 28, 33, 14, 11, 38]),
    two_weeks: ok([32, 36, 31, 45, 42, 50, 47]),
    area_week: ok([32, 36, 31, 45, 42, 50, 47]),
    by_product: feedState(now, {
      status: 'ok',
      source: SHOP,
      data: { points: parts.map((x, index) => ({ x, y: [1400, 560, 500, 480, 390, 120, 60][index] })) },
    }),
  })
}

export function tableSample(now: Date): PageMessage {
  const rows = [
    { item: 'Coffee', sold: 64, sales: 1408 },
    { item: 'Tea', sold: 51, sales: 561 },
    { item: 'Cups', sold: 22, sales: 506 },
    { item: 'Gift boxes', sold: 16, sales: 480 },
    { item: 'Filters', sold: 33, sales: 396 },
  ]
  const columns = [
    { key: 'item', label: 'Item' },
    { key: 'sold', label: 'Sold', format: { style: 'number' } },
    { key: 'sales', label: 'Sales', format: MONEY },
  ]
  return sampleMessage('sample_table', ['tables'], [
    row('tables', ['best', 'latest']),
    table('best', 'Best sellers this week', 'best', columns, 5),
    table('latest', 'Latest orders', 'latest', columns, 3),
  ], {
    best: feedState(now, { status: 'ok', source: SHOP, data: { rows, total: 23 } }),
    latest: feedState(now, { status: 'ok', source: SHOP, data: { rows } }),
  })
}

export function wordsSample(): PageMessage {
  return sampleMessage('sample_words', ['title', 'intro'], [
    heading('title', 'This week'),
    paragraph('intro', 'Orders and sales come from the shop every hour. Returns count when the shop records them, not when the money leaves.'),
  ], {})
}

/** Columns of two, three and four plain figures. */
export function columnsSample(now: Date): PageMessage {
  const sizes = [2, 3, 4]
  const tiles = sizes.flatMap((size) => Array.from({ length: size }, (_, index) => `c${size}_${index + 1}`))
  return sampleMessage(
    'sample_columns',
    sizes.flatMap((size) => [`cols_${size}_title`, `cols_${size}`]),
    [
      ...sizes.map((size) => heading(`cols_${size}_title`, columnsOf(size))),
      ...sizes.map((size) => row(`cols_${size}`, tiles.filter((id) => id.startsWith(`c${size}_`)))),
      ...tiles.map((id) => stat(id, 'Tile', id, { withChange: false })),
    ],
    Object.fromEntries(tiles.map((id, index) => [id, feedState(now, { status: 'ok', source: SHOP, data: { value: 12 + index * 11 } })])),
  )
}
