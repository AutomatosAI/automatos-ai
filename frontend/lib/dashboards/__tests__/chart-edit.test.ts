/**
 * PRD-300, more chart kinds — switching a chart's kind keeps its data where it fits and refuses with a sentence where
 * it does not; a target's ring and a figure's trend line are written on, and left out when off. No edit changes a
 * feed, and none touches the message given. A binding reads one series of a live feed only at `series/<n>/points`
 * with no leading zero, as the server's figure_feed.TELEMETRY_POINTS.
 */
import { describe, expect, it } from 'vitest'

import { ruleOf } from '@/lib/a2ui/chart-kinds'
import { CHART_KINDS, type ChartKind } from '@/lib/a2ui/limits'
import { boundFeedKey, chartDataOf, kindRefusal, setChartKind, setProgressRing, setStatTrend } from '../chart-edit'
import { componentOf, feedsOf } from '../document'
import { NOT_A_CHART } from '../labels'
import {
  KIND_KEEPS_GRID,
  KIND_KEEPS_PAIRS,
  KIND_NEEDS_GRID,
  KIND_NEEDS_PAIRS,
  NOT_A_FIGURE_TREND,
  NOT_A_PROGRESS_RING,
  TREND_NEEDS_DATES,
  kindSeries,
} from '../labels-charts'
import { CHART_DOCUMENT } from './chart-fixtures'

function refusalOf(id: string, kind: ChartKind): string | null {
  return setChartKind(CHART_DOCUMENT, id, kind).refused
}

const ONE_SERIES_POINTS: readonly ChartKind[] = [
  'bar', 'line', 'area', 'parts', 'bar-horizontal', 'pie', 'donut', 'treemap', 'funnel', 'radar',
]

describe('the data family of a chart', () => {
  it('is read from the feed each series binds to, else from its own kind', () => {
    const feeds = feedsOf(CHART_DOCUMENT)
    const family = (id: string) => chartDataOf(componentOf(CHART_DOCUMENT, id)!, feeds)
    expect(['one', 'two', 'literal'].map(family)).toEqual(['points', 'points', 'points'])
    expect(family('pairs')).toBe('pairs')
    expect(family('literal_scatter')).toBe('pairs')
    expect(family('grid')).toBe('grid')
    expect(family('literal_grid')).toBe('grid')
  })
})

describe('the feed a binding reads', () => {
  it('reads one series of a live feed only where its number has no leading zero, as the server does', () => {
    for (const n of ['0', '1', '10', '23']) {
      expect(boundFeedKey({ '@path': `/feeds/requests/data/series/${n}/points` })).toBe('requests')
    }
    for (const n of ['007', '00', '01']) {
      expect(boundFeedKey({ '@path': `/feeds/requests/data/series/${n}/points` })).toBeNull()
    }
  })

  it('reads no feed from a near-miss path or a literal', () => {
    for (const path of ['/feeds/requests/data/series/0/pointz', '/feeds/requests/data/a/b', '/feeds/requests/points']) {
      expect(boundFeedKey({ '@path': path })).toBeNull()
    }
    expect(boundFeedKey({ '@path': '/feeds/requests/data/points' })).toBe('requests')
    expect(boundFeedKey([{ x: 'Mon', y: 1 }])).toBeNull()
  })
})

describe("switching a chart's kind", () => {
  it('keeps one series of points as any kind of points that takes one series', () => {
    for (const kind of ONE_SERIES_POINTS) {
      const edited = setChartKind(CHART_DOCUMENT, 'one', kind)
      expect(edited.refused).toBeNull()
      expect(componentOf(edited.message, 'one')?.kind).toBe(kind)
      expect(componentOf(edited.message, 'one')?.series).toEqual(componentOf(CHART_DOCUMENT, 'one')?.series)
    }
  })

  it('keeps two series as bars, lines, areas, stacks, bars with a line or a radar', () => {
    for (const kind of ['bar', 'line', 'area', 'bar-stacked', 'bar-line', 'area-stacked', 'radar'] as const) {
      expect(refusalOf('two', kind)).toBeNull()
    }
  })

  it("reads each series of a live feed as points, so a stack of them can go back to lines", () => {
    const feeds = { requests: { source: { kind: 'datasource' }, shape: { kind: 'series' } } }
    const series = [0, 1].map((at) => ({ label: `Service ${at}`, points: { '@path': `/feeds/requests/data/series/${at}/points` } }))
    const stack = { id: 'live', component: 'Chart', label: 'Requests', kind: 'bar-stacked', series, feed: 'requests' }
    for (const kind of ['bar', 'line', 'area', 'bar-stacked', 'area-stacked', 'bar-line', 'radar'] as const) {
      expect(kindRefusal(stack, feeds, kind)).toBeNull()
    }
    const single = { ...stack, kind: 'area-stacked', series: series.slice(0, 1) }
    expect(chartDataOf(single, feeds)).toBe('points')
    expect(kindRefusal(single, feeds, 'line')).toBeNull()
  })

  it('refuses a kind that takes fewer or more series, with the sentence that says how many', () => {
    expect(refusalOf('two', 'pie')).toBe(kindSeries('pie', ruleOf('pie'), 2))
    expect(refusalOf('two', 'pie')).toBe('A pie shows one set of figures, and this chart shows 2: choose bars, lines or an area, or ask Auto.')
    expect(refusalOf('one', 'bar-stacked')).toBe(
      'Stacked bars show 2 to 5 sets of figures, or one set split into groups, and this chart shows 1: choose bars, lines or ' +
        'an area, or ask Auto.',
    )
    expect(refusalOf('one', 'bar-line')).toBe(kindSeries('bar-line', ruleOf('bar-line'), 1))
  })

  it('refuses a scatter or a heatmap from points: their data is another kind', () => {
    expect(refusalOf('one', 'scatter')).toBe(KIND_NEEDS_PAIRS)
    expect(refusalOf('one', 'heatmap')).toBe(KIND_NEEDS_GRID)
    expect(refusalOf('literal', 'heatmap')).toBe(KIND_NEEDS_GRID)
  })

  it('keeps pairs a scatter, whatever else is asked', () => {
    for (const kind of CHART_KINDS.filter((kind) => kind !== 'scatter')) {
      expect(refusalOf('pairs', kind)).toBe(KIND_KEEPS_PAIRS)
      expect(refusalOf('literal_scatter', kind)).toBe(KIND_KEEPS_PAIRS)
    }
    expect(refusalOf('pairs', 'scatter')).toBeNull()
  })

  it('keeps a grid a heatmap, stacked bars or stacked areas', () => {
    for (const kind of ['heatmap', 'bar-stacked', 'area-stacked'] as const) {
      expect(refusalOf('grid', kind)).toBeNull()
      expect(refusalOf('literal_grid', kind)).toBeNull()
    }
    for (const kind of ['bar', 'line', 'pie', 'bar-line', 'radar', 'scatter'] as const) {
      expect(refusalOf('grid', kind)).toBe(KIND_KEEPS_GRID)
    }
  })

  it("says every refusal in a person's words: never a feed, a shape or a key", () => {
    const refusals = CHART_KINDS.flatMap((kind) => ['one', 'two', 'pairs', 'grid'].map((id) => refusalOf(id, kind)))
    const sentences = [...refusals, setStatTrend(CHART_DOCUMENT, 'flat', true).refused]
    for (const sentence of sentences.filter((refused): refused is string => refused !== null)) {
      expect(sentence).not.toMatch(/\b(feed|feeds|shape|series|pairs|grid|group|points)\b/i)
    }
  })

  it('refuses a part that is not a chart, and a kind that is none of the fifteen', () => {
    expect(refusalOf('joined', 'bar')).toBe(NOT_A_CHART)
    const chart = componentOf(CHART_DOCUMENT, 'one')!
    expect(kindRefusal(chart, feedsOf(CHART_DOCUMENT), 'columns' as ChartKind)).toBe(NOT_A_CHART)
  })

  it('never changes a feed, and leaves the message given untouched', () => {
    const frozen = JSON.stringify(CHART_DOCUMENT)
    const edited = setChartKind(CHART_DOCUMENT, 'one', 'pie')
    expect(feedsOf(edited.message)).toEqual(feedsOf(CHART_DOCUMENT))
    expect(JSON.stringify(CHART_DOCUMENT)).toBe(frozen)
  })
})

describe("a target's ring", () => {
  it('writes ring on, and leaves it out when off, so off again matches the page before', () => {
    const on = setProgressRing(CHART_DOCUMENT, 'goal', true)
    expect(on.refused).toBeNull()
    expect(componentOf(on.message, 'goal')?.ring).toBe(true)
    const off = setProgressRing(on.message, 'goal', false)
    expect(componentOf(off.message, 'goal')).not.toHaveProperty('ring')
    expect(off.message).toEqual(CHART_DOCUMENT)
  })

  it('refuses any part but a figure against its target', () => {
    expect(setProgressRing(CHART_DOCUMENT, 'joined', true).refused).toBe(NOT_A_PROGRESS_RING)
  })
})

describe("a figure's trend line", () => {
  it('binds the trend to its own feed when that feed has a trend, and leaves it out when off', () => {
    const on = setStatTrend(CHART_DOCUMENT, 'joined', true)
    expect(on.refused).toBeNull()
    expect(componentOf(on.message, 'joined')?.trend).toEqual({ '@path': '/feeds/signups/data/trend' })
    expect(feedsOf(on.message)).toEqual(feedsOf(CHART_DOCUMENT))
    expect(setStatTrend(on.message, 'joined', false).message).toEqual(CHART_DOCUMENT)
  })

  it('takes the trend from the feed its value reads when it names no feed, as the server does', () => {
    const on = setStatTrend(CHART_DOCUMENT, 'bound_only', true)
    expect(on.refused).toBeNull()
    expect(componentOf(on.message, 'bound_only')?.trend).toEqual({ '@path': '/feeds/signups/data/trend' })
    expect(setStatTrend(on.message, 'bound_only', false).message).toEqual(CHART_DOCUMENT)
  })

  it('refuses a trend for a figure written as a number with no feed', () => {
    const refused = setStatTrend(CHART_DOCUMENT, 'written', true)
    expect(refused.refused).toBe(TREND_NEEDS_DATES)
    expect(refused.message).toBe(CHART_DOCUMENT)
  })

  it('refuses a trend where the feed gives none, and any part but a figure', () => {
    expect(setStatTrend(CHART_DOCUMENT, 'flat', true).refused).toBe(TREND_NEEDS_DATES)
    expect(setStatTrend(CHART_DOCUMENT, 'flat', false).refused).toBeNull()
    expect(setStatTrend(CHART_DOCUMENT, 'goal', true).refused).toBe(NOT_A_FIGURE_TREND)
  })
})
