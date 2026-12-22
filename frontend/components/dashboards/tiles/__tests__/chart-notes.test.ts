/**
 * PRD-300, more chart kinds (14 Dec 2026), review fix — the footer under a chart that draws fewer figures than it holds.
 * A scatter's "Showing N of total" reads the feed's `total`, which is one feed's: said only when the chart has one
 * series. A heatmap's "Showing N of M columns" is said only for date columns cut to the newest; weekdays and hours are
 * never cut, so they never carry it. Telemetry follow-up (15 Dec 2026): a chart that draws fewer of a telemetry feed's
 * `series` than its query answered says "Showing 1 of 3 series", when its kind has no note of its own and every series
 * is bound to the tile's own feed; "of 20 or more" when the answer is as long as the server keeps.
 */
import { describe, expect, it } from 'vitest'

import { showing } from '@/lib/dashboards/labels'
import { notDrawn, showingColumns, showingSeries } from '@/lib/dashboards/labels-chart-view'

import { TELEMETRY_SERIES_MOST, chartNoteOf, seriesNoteOf } from '../chart-notes'

const shops = (label: string) => ({ label, points: [{ x: 12, y: 340 }, { x: 3, y: 90 }] })
const FEED = { total: 40 }

function heatOf(columns: readonly string[]) {
  return [{ label: 'Orders', points: columns.map((x, at) => ({ x, group: 'All', y: at })) }]
}

describe('the scatter’s footer', () => {
  it('says how many of the feed’s points it shows when the chart has one series', () => {
    expect(chartNoteOf('scatter', [shops('North')], 600, FEED)).toBe(showing(2, 40))
    expect(chartNoteOf('scatter', [shops('North')], 600, { total: 2 })).toBeNull()
  })

  it('says nothing when the chart has more than one series', () => {
    expect(chartNoteOf('scatter', [shops('North'), shops('South')], 600, FEED)).toBeNull()
  })
})

describe('the heatmap’s footer', () => {
  it('says how many date columns a narrow tile shows', () => {
    const october = Array.from({ length: 31 }, (_unused, at) => `2026-10-${String(at + 1).padStart(2, '0')}`)
    expect(chartNoteOf('heatmap', heatOf(october), 120, null)).toBe(showingColumns(5, 31))
  })

  it('says nothing for hours, which are all kept however narrow the tile', () => {
    const hours = Array.from({ length: 24 }, (_unused, at) => `${String(at).padStart(2, '0')}:00`)
    expect(chartNoteOf('heatmap', heatOf(hours), 120, null)).toBeNull()
  })
})

describe('a chart that draws fewer of a telemetry feed’s series than its query answered', () => {
  const requests = (label: string) => ({ label, points: [{ x: '2026-12-15T09:00:00Z', y: 4 }, { x: '2026-12-15T10:00:00Z', y: 7 }] })
  const answering = (count: number) => ({ series: Array.from({ length: count }, (_unused, at) => requests(`Route ${at}`)) })
  const ANSWERED = answering(3)
  const OWN = true

  it.each(['line', 'bar', 'area'] as const)('a %s on its own feed says how many of the series it draws', (kind) => {
    expect(chartNoteOf(kind, [requests('GET')], 600, ANSWERED, OWN)).toBe(showingSeries(1, 3, false))
    expect(chartNoteOf(kind, [requests('GET'), requests('POST')], 600, ANSWERED, OWN)).toBe(showingSeries(2, 3, false))
    expect(showingSeries(1, 3, false)).toBe('Showing 1 of 3 series')
  })

  it('says nothing unless every series is bound to the tile’s own feed, nor when that is not said', () => {
    expect(chartNoteOf('line', [requests('GET')], 600, ANSWERED, false)).toBeNull()
    expect(chartNoteOf('line', [requests('GET')], 600, ANSWERED)).toBeNull()
    expect(seriesNoteOf([requests('GET')], ANSWERED, false)).toBeNull()
  })

  it('says "or more" when the answer holds as many series as the server keeps', () => {
    expect(TELEMETRY_SERIES_MOST).toBe(20)
    expect(chartNoteOf('line', [requests('GET')], 600, answering(20), OWN)).toBe(showingSeries(1, 20, true))
    expect(showingSeries(1, 20, true)).toBe('Showing 1 of 20 or more series')
    expect(chartNoteOf('line', [requests('GET')], 600, answering(19), OWN)).toBe('Showing 1 of 19 series')
  })

  it('says nothing when it draws every series the query answered', () => {
    expect(chartNoteOf('line', ANSWERED.series, 600, ANSWERED, OWN)).toBeNull()
    expect(chartNoteOf('line', [requests('GET')], 600, { series: [requests('GET')] }, OWN)).toBeNull()
  })

  it('says nothing when the feed’s data is missing or holds no series list', () => {
    for (const data of [null, undefined, {}, { series: null }, { series: 'three' }, { series: { length: 3 } }, { points: [1, 2, 3] }]) {
      expect(chartNoteOf('line', [requests('GET')], 600, data, OWN)).toBeNull()
    }
  })

  it('says nothing when the chart has nothing to draw', () => {
    expect(seriesNoteOf([], ANSWERED, OWN)).toBeNull()
    expect(seriesNoteOf([{ label: 'GET', points: [] }], ANSWERED, OWN)).toBeNull()
  })

  it('gives way to the kind’s own note', () => {
    const many = { label: 'GET', points: Array.from({ length: 20 }, (_unused, at) => ({ x: `Path ${at}`, y: at })) }
    expect(chartNoteOf('bar-horizontal', [many], 600, ANSWERED, OWN)).toBe(showing(12, 20))
  })
})

describe('a whole or a funnel with values at zero or below', () => {
  const signed = [{ label: 'Profit', points: [{ x: 'North', y: 40 }, { x: 'South', y: -15 }, { x: 'West', y: 0 }, { x: 'East', y: 10 }] }]

  it('says how many values it does not draw and why, for every kind that draws only values above zero', () => {
    for (const kind of ['parts', 'pie', 'donut', 'treemap', 'funnel'] as const) {
      expect(chartNoteOf(kind, signed, 600, null)).toBe(notDrawn(2))
    }
    expect(notDrawn(2)).toBe('2 values at zero or below are not drawn: a part needs a value above zero.')
    expect(notDrawn(1)).toBe('1 value at zero or below is not drawn: a part needs a value above zero.')
  })

  it('says nothing when every value is above zero, and a bar chart draws its negatives', () => {
    expect(chartNoteOf('pie', [{ label: 'Profit', points: [{ x: 'North', y: 40 }] }], 600, null)).toBeNull()
    expect(chartNoteOf('bar', signed, 600, null)).toBeNull()
  })

  it('says a funnel’s cut first, then what it does not draw', () => {
    const stages = [{ label: 'Visits', points: [...Array.from({ length: 9 }, (_unused, at) => ({ x: `S${at}`, y: 100 - at })), { x: 'Lost', y: -3 }] }]
    expect(chartNoteOf('funnel', stages, 600, null)).toBe(`${showing(8, 9)} · ${notDrawn(1)}`)
  })
})
