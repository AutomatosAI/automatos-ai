/**
 * PRD-300, more chart kinds (14 Dec 2026) — the components page's samples of the eleven chart kinds that came after
 * bars, lines, areas and the divided bar, laid out by width as a dashboard lays them out:
 * - a half each: bars across (ten products), stacked bars from a grid of days and statuses;
 * - the whole width: stacked areas of three series over seven days;
 * - two-thirds and a third: bars with a target line in the same unit, a pie;
 * - a third each: a donut of eight parts (its smallest fold into Other), a treemap, a funnel of five stages;
 * - a half each: a radar of two series over six categories, a scatter of three series whose first has more points than
 *   it draws (its footer says how many);
 * - the whole width: a heatmap of twelve hours over 31 days, then a quarter-width copy, which cuts its columns.
 * Then a pie and a heatmap in states 1 to 6 (working, waiting, nothing, part, out of date, failed), and the figures a
 * chart cannot draw (a radar of two categories, a scatter with no pair of numbers), each saying why.
 *
 * Made-up shops, products and figures. Pure: the clock is given; every figure comes from a formula, never a random
 * draw, so the page is the same each time.
 */
import type { PartWidth } from '@/lib/a2ui/limits'
import { STATE_TITLES } from '@/lib/dashboards/labels'
import type { FeedData, FeedState, PageComponent, PageMessage } from '@/lib/dashboards/types'

import { SHOP, bound, chart, feedState, paragraph, points, row, sampleMessage } from './sample-parts'
import { STATES } from './sample-states'

type Point = { readonly x: string | number; readonly y: number; readonly group?: string; readonly label?: string }

const MONEY = { style: 'currency', currency: 'EUR', digits: 0 } as const
const PRODUCTS = ['Coffee', 'Tea', 'Cups', 'Gift boxes', 'Filters', 'Mugs', 'Spoons', 'Grinders', 'Kettles', 'Scales']
const STATUSES = ['Open', 'Waiting', 'Closed']
const HOURS = Array.from({ length: 12 }, (_, index) => `${String(8 + index).padStart(2, '0')}:00`)
const DAYS = Array.from({ length: 31 }, (_, index) => `Day ${index + 1}`)
/** How busy each hour is, from 08:00: a peak at noon and another after work. */
const HOUR_PEAKS = [2, 4, 7, 11, 13, 9, 6, 7, 10, 12, 8, 4]
/** The scatter's first series has more shoppers than a chart draws: it draws 500 and says how many there are. */
const SHOPPERS = 500
const SHOPPERS_IN_ALL = 1240
/** How many states the chart kinds are shown in: 1 Working to 6 Failed. */
const STATES_SHOWN = 6

function parts(names: readonly string[], values: readonly number[]): readonly { x: string; y: number }[] {
  return names.map((x, index) => ({ x, y: values[index] }))
}

function ok(now: Date, data: FeedData): FeedState {
  return feedState(now, { status: 'ok', source: SHOP, data })
}

function sized(component: PageComponent, width: PartWidth): PageComponent {
  return { ...component, width }
}

/** Tickets by day and status: one series whose points carry their group, as a grid shape gives them. */
function ticketGrid(): readonly Point[] {
  return Array.from({ length: 7 }, (_, day) =>
    STATUSES.map((group, at) => ({ x: `Day ${day + 1}`, group, y: [6, 3, 9][at] + ((day * (at + 2)) % 5) })),
  ).flat()
}

/** Orders by hour of the day over 31 days: quieter at the weekend. */
function hourGrid(): readonly Point[] {
  return DAYS.flatMap((x, day) =>
    HOURS.map((group, hour) => ({ x, group, y: Math.max(HOUR_PEAKS[hour] + ((day * 7 + hour * 3) % 5) - (day % 7 >= 5 ? 3 : 0), 0) })),
  )
}

/** Shoppers' visits against their spend, roughly in proportion. */
function shoppers(count: number, step: number, lift: number, name: string): readonly Point[] {
  return Array.from({ length: count }, (_, index) => {
    const x = 2 + ((index * step) % 60)
    return { x, y: Math.round(x * lift + ((index * 53) % 90)), label: `${name} ${index + 1}` }
  })
}

function scatter(): PageComponent {
  return {
    id: 'scatter',
    component: 'Chart',
    label: 'Visits against spend, by shop',
    kind: 'scatter',
    series: [
      { label: 'North shop', points: bound('scatter', 'points') },
      { label: 'Market stall', points: shoppers(30, 7, 2.1, 'Stall shopper') },
      { label: 'Online', points: shoppers(30, 11, 4.4, 'Online shopper') },
    ],
    format: MONEY,
    feed: 'scatter',
    width: 'half',
  }
}

function kindParts(): readonly PageComponent[] {
  return [
    sized(chart('across', 'Units sold this month, by product', 'bar-horizontal', 'across', [], 'Units'), 'half'),
    sized(chart('stacked', 'Tickets by day and status', 'bar-stacked', 'stacked', [], 'Tickets'), 'half'),
    sized(chart('area_stacked', 'Orders by day, by where they came from', 'area-stacked', 'area_stacked', [
      { label: 'Shop', points: points([14, 18, 12, 20, 22, 30, 26], 'Day ') },
      { label: 'Market stall', points: points([6, 4, 9, 7, 11, 16, 12], 'Day ') },
    ], 'Online'), 'full'),
    sized(chart('bar_line', 'Orders by day, against the target', 'bar-line', 'bar_line', [
      { label: 'Target', points: points([40, 40, 40, 40, 40, 40, 40], 'Day ') },
    ], 'Orders'), 'two-thirds'),
    sized(chart('pie', 'Where orders come from', 'pie', 'pie', [], 'Orders'), 'third'),
    sized({ ...chart('donut', 'Sales this month, by product', 'donut', 'donut', [], 'Sales'), format: MONEY }, 'third'),
    sized({ ...chart('treemap', 'Stock value, by product', 'treemap', 'treemap', [], 'Stock'), format: MONEY }, 'third'),
    sized(chart('funnel', 'From visit to order', 'funnel', 'funnel', [], 'Shoppers'), 'third'),
    sized(chart('radar', 'Shop ratings, this month and last', 'radar', 'radar', [
      { label: 'Last month', points: parts(['Speed', 'Price', 'Range', 'Service', 'Packing', 'Returns'], [3, 4, 3, 4, 2, 3]) },
    ], 'This month'), 'half'),
    scatter(),
    sized(chart('heatmap', 'Orders by hour, this month', 'heatmap', 'heatmap', [], 'Orders'), 'full'),
    sized(chart('heatmap_cut', 'Orders by hour, narrow', 'heatmap', 'heatmap', [], 'Orders'), 'quarter'),
  ]
}

function kindData(now: Date): Readonly<Record<string, FeedState>> {
  return {
    across: ok(now, { points: parts(PRODUCTS, [64, 51, 22, 16, 33, 28, 12, 9, 7, 5]) }),
    stacked: ok(now, { points: ticketGrid(), total: STATUSES.length }),
    area_stacked: ok(now, { points: points([22, 24, 26, 27, 29, 21, 19], 'Day ') }),
    bar_line: ok(now, { points: points([36, 42, 38, 47, 51, 29, 33], 'Day ') }),
    pie: ok(now, { points: parts(['Online', 'Shop', 'Market stall', 'Phone'], [210, 140, 60, 25]) }),
    donut: ok(now, { points: parts(PRODUCTS.slice(0, 8), [1400, 560, 500, 480, 390, 120, 60, 45]) }),
    treemap: ok(now, { points: parts(PRODUCTS, [5200, 3100, 900, 1200, 400, 1500, 300, 2600, 1800, 1100]) }),
    funnel: ok(now, { points: parts(['Visits', 'Product views', 'Added to basket', 'Checkout', 'Ordered'], [4200, 2600, 900, 520, 410]) }),
    radar: ok(now, { points: parts(['Speed', 'Price', 'Range', 'Service', 'Packing', 'Returns'], [4, 3, 5, 4, 3, 2]) }),
    scatter: ok(now, { points: shoppers(SHOPPERS, 13, 3.2, 'Shopper'), total: SHOPPERS_IN_ALL }),
    heatmap: ok(now, { points: hourGrid(), total: HOURS.length }),
  }
}

/** Every new chart kind, laid out by width, with made-up figures. */
export function chartKindsSample(now: Date): PageMessage {
  const components = kindParts()
  return sampleMessage('sample_chart_kinds', components.map((component) => component.id), components, kindData(now))
}

/** The figures a state shows: none where it has none, an empty list where it shows nothing, else `figures`. */
function figuresIn(data: FeedData | null, figures: FeedData): FeedData | null {
  if (data === null) return null
  return Array.isArray(data.points) && data.points.length === 0 ? data : figures
}

/** A state's facts with `figures` in place of the sample chart's own, where it kept any. */
function inState(now: Date, index: number, figures: FeedData): FeedState {
  const facts = STATES[index].chart
  return feedState(now, { ...facts, data: figuresIn(facts.data, figures), source: STATES[index].source })
}

function statePair(key: string, title: string): readonly PageComponent[] {
  return [
    paragraph(`${key}_kinds_title`, title),
    row(`${key}_kinds_row`, [`${key}_pie`, `${key}_heat`]),
    chart(`${key}_pie`, 'Where orders come from', 'pie', `${key}_pie`, [], 'Orders'),
    chart(`${key}_heat`, 'Orders by hour, this month', 'heatmap', `${key}_heat`, [], 'Orders'),
  ]
}

/** A pie and a heatmap in states 1 to 6, as one message; each state named by a line of text over its row. */
export function chartStatesSample(now: Date, surfaceId: string): PageMessage {
  const shown = STATES.slice(0, STATES_SHOWN)
  const pie = { points: parts(['Online', 'Shop', 'Market stall', 'Phone'], [210, 140, 60, 25]) }
  const heat = { points: hourGrid(), total: HOURS.length }
  return sampleMessage(
    surfaceId,
    shown.flatMap((sample) => [`${sample.key}_kinds_title`, `${sample.key}_kinds_row`]),
    shown.flatMap((sample, index) => statePair(sample.key, STATE_TITLES[index])),
    Object.fromEntries(shown.flatMap((sample, index) => [
      [`${sample.key}_pie`, inState(now, index, pie)],
      [`${sample.key}_heat`, inState(now, index, heat)],
    ])),
  )
}

/** Figures a chart cannot draw as its kind, each saying why: a radar of two categories, a scatter of no number pairs. */
export function chartUnfitSample(now: Date): PageMessage {
  return sampleMessage('sample_chart_unfit', ['unfit'], [
    row('unfit', ['two_sides', 'no_pairs']),
    chart('two_sides', 'Shop ratings, two only', 'radar', 'two_sides', [], 'This month'),
    chart('no_pairs', 'Visits against spend, by name', 'scatter', 'no_pairs', [], 'Shoppers'),
  ], {
    two_sides: ok(now, { points: parts(['Speed', 'Price'], [4, 3]) }),
    no_pairs: ok(now, { points: parts(['North shop', 'Market stall'], [12, 7]) }),
  })
}
