/**
 * PRD-300 US-210 — a chart's series read for drawing, its text alternative for each kind, and parts of a whole kept
 * to five: the five largest, in their own order, never an invented "Other".
 */
import { describe, expect, it } from 'vitest'

import { CHART_KIND_ALT, chartAlt, partAlt } from '@/lib/dashboards/labels'
import { SERIES_COLOURS, barFillsOf, chartAltOf, partsInAll, partsOf, pointsOf, seriesOf, spanOf } from '../chart-data'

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

  it('spans the first and last x of the first series that has points', () => {
    expect(spanOf(WEEK)).toEqual(['Mon', 'Sun'])
    expect(spanOf([{ label: 'Empty', points: [] }])).toBeNull()
  })
})

describe('the text alternative', () => {
  it('names the tile, its span and its kind for bars, lines and areas', () => {
    expect(chartAltOf('Orders by day', 'bar', WEEK)).toBe('Orders by day, Mon to Sun: bar chart')
    expect(chartAltOf('Orders by day', 'line', WEEK)).toBe('Orders by day, Mon to Sun: line chart')
    expect(chartAltOf('Orders by day', 'area', WEEK)).toBe('Orders by day, Mon to Sun: area chart')
  })

  it('names the tile and its kind alone when there is nothing to draw', () => {
    expect(chartAltOf('Orders by day', 'bar', [])).toBe('Orders by day: bar chart')
    expect(chartAltOf('Orders by day', 'parts', [])).toBe(chartAlt('Orders by day', CHART_KIND_ALT.parts, null))
  })

  it('names each part drawn and its share', () => {
    const alt = chartAltOf('Sales by item', 'parts', SEVEN)
    expect(alt).toBe(`Sales by item: parts of a whole: ${['A', 'B', 'D', 'E', 'G'].map((x, i) => partAlt(x, ['8%', '40%', '16%', '12%', '24%'][i])).join(', ')}`)
  })
})

describe('parts of a whole', () => {
  it('draws the five largest of seven, in their own order, sharing the five drawn', () => {
    const parts = partsOf(SEVEN)
    expect(parts.map((part) => part.label)).toEqual(['A', 'B', 'D', 'E', 'G'])
    expect(parts.map((part) => part.share)).toEqual(['8%', '40%', '16%', '12%', '24%'])
    expect(parts.map((part) => part.index)).toEqual([0, 1, 2, 3, 4])
    expect(partsInAll(SEVEN)).toBe(7)
  })

  it('never invents an Other part', () => {
    expect(partsOf(SEVEN).some((part) => part.label === 'Other')).toBe(false)
    expect(partsOf(SEVEN)).toHaveLength(5)
  })
})

describe('colouring each bar (12 Dec)', () => {
  it('gives each bar of a bar chart of one series the next of the theme chart colours, from the first again after the fifth', () => {
    expect(barFillsOf('bar', WEEK, true)).toEqual(SERIES_COLOURS.slice(0, 3))
    expect(barFillsOf('bar', SEVEN, true)).toEqual([...SERIES_COLOURS, SERIES_COLOURS[0], SERIES_COLOURS[1]])
  })

  it('leaves the bars in their series colour when off, on another kind, or with two series', () => {
    expect(barFillsOf('bar', WEEK, undefined)).toBeNull()
    expect(barFillsOf('bar', WEEK, false)).toBeNull()
    expect(barFillsOf('line', WEEK, true)).toBeNull()
    expect(barFillsOf('area', WEEK, true)).toBeNull()
    expect(barFillsOf('parts', WEEK, true)).toBeNull()
    expect(barFillsOf('bar', [...WEEK, { label: 'Last week', points: WEEK[0].points }], true)).toBeNull()
  })
})
