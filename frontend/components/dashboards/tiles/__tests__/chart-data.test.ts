/**
 * PRD-300 US-210 — a chart's series read for drawing (a point keeps the `group` and `label` the newer kinds read, 14 Dec
 * 2026), its text alternative for each kind, and "colour each bar" with one colour past five bars (ruling 6). Parts of
 * a whole and their "Other" are in ./chart-folds.test.ts.
 */
import { describe, expect, it } from 'vitest'

import { CHART_KIND_ALT } from '@/lib/dashboards/labels'
import { chartAlt, otherParts, partAlt } from '@/lib/dashboards/labels-chart-view'

import { chartAltOf } from '../chart-alt'
import { SERIES_COLOURS, barFillsOf } from '../chart-colours'
import { pointsOf, rowsOf, seriesOf, spanOf, xsOf } from '../chart-data'

const WEEK = [{ label: 'This week', points: [{ x: 'Mon', y: 3 }, { x: 'Tue', y: 5 }, { x: 'Sun', y: 2 }] }]
const SEVEN = [{
  label: 'Sales',
  points: [
    { x: 'A', y: 10 }, { x: 'B', y: 50 }, { x: 'C', y: 5 }, { x: 'D', y: 20 }, { x: 'E', y: 15 }, { x: 'F', y: 1 }, { x: 'G', y: 30 },
  ],
}]

describe('reading series', () => {
  it('keeps only real points, and leaves out a series with no label', () => {
    expect(pointsOf([{ x: 'a', y: 1 }, { x: 'b' }, 'c', { x: 2, y: Number.NaN }, { x: 3, y: 4 }])).toEqual([{ x: 'a', y: 1 }, { x: 3, y: 4 }])
    expect(seriesOf([{ points: [] }, { label: 'One', points: undefined }])).toEqual([{ label: 'One', points: [] }])
    expect(seriesOf(undefined)).toEqual([])
  })

  it('keeps a point’s group and label when they are text or a number, and nothing else', () => {
    expect(pointsOf([{ x: 'Mon', y: 4, group: '09:00' }, { x: 12, y: 340, label: 'Shop A' }, { x: 1, y: 2, group: true, label: null }]))
      .toEqual([{ x: 'Mon', y: 4, group: '09:00' }, { x: 12, y: 340, label: 'Shop A' }, { x: 1, y: 2 }])
  })

  it('spans the first and last x of the first series that has points', () => {
    expect(spanOf(WEEK)).toEqual(['Mon', 'Sun'])
    expect(spanOf([{ label: 'Empty', points: [] }])).toBeNull()
  })

  it('lines the series up by x, each x once in the order it first comes', () => {
    const two = [...WEEK, { label: 'Last week', points: [{ x: 'Tue', y: 1 }, { x: 'Wed', y: 6 }] }]
    expect(xsOf(two)).toEqual(['Mon', 'Tue', 'Sun', 'Wed'])
    expect(rowsOf(two)).toEqual([
      { x: 'Mon', s0: 3 }, { x: 'Tue', s0: 5, s1: 1 }, { x: 'Sun', s0: 2 }, { x: 'Wed', s1: 6 },
    ])
  })
})

describe('the text alternative', () => {
  it('names the tile, its span and its kind for bars, lines and areas, as before', () => {
    expect(chartAltOf('Orders by day', 'bar', WEEK)).toBe('Orders by day, Mon to Sun: bar chart')
    expect(chartAltOf('Orders by day', 'line', WEEK)).toBe('Orders by day, Mon to Sun: line chart')
    expect(chartAltOf('Orders by day', 'area', WEEK)).toBe('Orders by day, Mon to Sun: area chart')
  })

  it('names the tile and its kind alone when there is nothing to draw', () => {
    expect(chartAltOf('Orders by day', 'bar', [])).toBe('Orders by day: bar chart')
    expect(chartAltOf('Orders by day', 'parts', [])).toBe(chartAlt('Orders by day', CHART_KIND_ALT.parts, null))
    expect(chartAltOf('Orders by day', 'heatmap', [])).toBe(chartAlt('Orders by day', CHART_KIND_ALT.heatmap, null))
  })

  it('names each part drawn and its share of the true whole, Other included', () => {
    const alt = chartAltOf('Sales by item', 'parts', SEVEN)
    const parts = [['B', '38%'], ['D', '15%'], ['E', '11%'], ['G', '23%'], [otherParts(3), '12%']].map(([x, share]) => partAlt(x, share))
    expect(alt).toBe(`Sales by item: parts of a whole: ${parts.join(', ')}`)
    expect(chartAltOf('Sales by item', 'pie', SEVEN)).toBe(`Sales by item: pie chart: ${parts.join(', ')}`)
  })
})

describe('colouring each bar (12 Dec; one colour past five bars, 14 Dec)', () => {
  it('gives each bar of a bar chart of one series the next of the theme chart colours, up to five bars', () => {
    expect(barFillsOf('bar', WEEK, true)).toEqual(SERIES_COLOURS.slice(0, 3))
    const five = [{ label: 'Sales', points: SEVEN[0].points.slice(0, 5) }]
    expect(barFillsOf('bar', five, true)).toEqual(SERIES_COLOURS)
  })

  it('draws one colour, never a cycled one, past five bars', () => {
    expect(barFillsOf('bar', SEVEN, true)).toBeNull()
  })

  it('leaves the bars in their series colour when off, on another kind, or with two series', () => {
    expect(barFillsOf('bar', WEEK, undefined)).toBeNull()
    expect(barFillsOf('bar', WEEK, false)).toBeNull()
    expect(barFillsOf('line', WEEK, true)).toBeNull()
    expect(barFillsOf('area', WEEK, true)).toBeNull()
    expect(barFillsOf('parts', WEEK, true)).toBeNull()
    expect(barFillsOf('bar-horizontal', WEEK, true)).toBeNull()
    expect(barFillsOf('bar', [...WEEK, { label: 'Last week', points: WEEK[0].points }], true)).toBeNull()
  })
})
