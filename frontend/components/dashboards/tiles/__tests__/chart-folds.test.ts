/**
 * PRD-300, more chart kinds (14 Dec 2026) — figures shaped for the kinds that do not draw them as they come: a whole
 * keeps four parts and folds the rest into "Other", every share of the TRUE whole (ruling 3: the parts chart used to
 * share the five it drew); a treemap folds past twelve; stacks from one grouped series fold past five; a heatmap's
 * cells take one of five equal steps; a funnel's stages run largest first with their share of the first.
 */
import { describe, expect, it } from 'vitest'

import { otherParts } from '@/lib/dashboards/labels-chart-view'

import { OTHER_COLOUR, SERIES_COLOURS } from '../chart-colours'
import type { ChartPoint } from '../chart-data'
import { TREEMAP_MOST, cellKey, drawnSeries, foldedParts, funnelStages, gridOf, partsOf, stackedSeries, stepOf } from '../chart-folds'

const SEVEN: readonly ChartPoint[] = [
  { x: 'A', y: 10 }, { x: 'B', y: 50 }, { x: 'C', y: 5 }, { x: 'D', y: 20 }, { x: 'E', y: 15 }, { x: 'F', y: 1 }, { x: 'G', y: 30 },
]
const MONEY = { style: 'currency', currency: 'EUR', digits: 0 } as const

describe('a whole of more parts than colours', () => {
  it('keeps the four largest in their own order and folds the rest into Other, of the true whole', () => {
    const parts = foldedParts(SEVEN)
    expect(parts.map((part) => part.label)).toEqual(['B', 'D', 'E', 'G', otherParts(3)])
    expect(parts.map((part) => part.value)).toEqual([50, 20, 15, 30, 16])
    expect(parts.map((part) => part.share)).toEqual(['38%', '15%', '11%', '23%', '12%'])
    expect(parts.map((part) => part.colour)).toEqual([...SERIES_COLOURS.slice(0, 4), OTHER_COLOUR])
    expect(parts.map((part) => part.other)).toEqual([false, false, false, false, true])
  })

  it('draws five parts or fewer as they are, with no Other, shares of their whole', () => {
    const five = foldedParts(SEVEN.slice(0, 5), MONEY)
    expect(five.map((part) => part.label)).toEqual(['A', 'B', 'C', 'D', 'E'])
    expect(five.map((part) => part.share)).toEqual(['10%', '50%', '5%', '20%', '15%'])
    expect(five.some((part) => part.other)).toBe(false)
    expect(five.map((part) => part.colour)).toEqual(SERIES_COLOURS)
  })

  it('leaves out parts at zero or under, and never repeats a colour', () => {
    const parts = foldedParts([{ x: 'A', y: 0 }, { x: 'B', y: -3 }, { x: 'C', y: 4 }])
    expect(parts.map((part) => part.label)).toEqual(['C'])
    expect(parts[0].share).toBe('100%')
  })

  it('reads the first series', () => {
    expect(partsOf([{ label: 'Sales', points: SEVEN }]).map((part) => part.label)).toEqual(['B', 'D', 'E', 'G', otherParts(3)])
    expect(partsOf([])).toEqual([])
  })

  it('folds a treemap past twelve', () => {
    const many = Array.from({ length: 15 }, (_unused, index) => ({ x: `P${index}`, y: index + 1 }))
    const parts = foldedParts(many, undefined, TREEMAP_MOST)
    expect(parts).toHaveLength(TREEMAP_MOST)
    expect(parts[TREEMAP_MOST - 1]).toMatchObject({ label: otherParts(4), value: 1 + 2 + 3 + 4, other: true })
  })
})

describe('stacks from one grouped series', () => {
  const grouped = (groups: readonly string[]) => [{
    label: 'Tickets',
    points: ['Mon', 'Tue'].flatMap((x, day) => groups.map((group, at) => ({ x, group, y: (at + 1) * (day + 1) }))),
  }]

  it('splits the series into one per group, in order, each lined up by x', () => {
    const stacks = stackedSeries(grouped(['open', 'closed']))
    expect(stacks.map((one) => one.label)).toEqual(['open', 'closed'])
    expect(stacks[1].points).toEqual([{ x: 'Mon', y: 2 }, { x: 'Tue', y: 4 }])
  })

  it('folds past five groups into Other, summed by x', () => {
    const stacks = stackedSeries(grouped(['a', 'b', 'c', 'd', 'e', 'f', 'g']))
    expect(stacks.map((one) => one.label)).toEqual(['d', 'e', 'f', 'g', otherParts(3)])
    expect(stacks[4]).toMatchObject({ other: true, points: [{ x: 'Mon', y: 1 + 2 + 3 }, { x: 'Tue', y: 2 + 4 + 6 }] })
  })

  it('leaves series with no group, and every kind but the stacked ones, as they come', () => {
    const plain = [{ label: 'Orders', points: [{ x: 'Mon', y: 3 }] }]
    expect(stackedSeries(plain)).toBe(plain)
    const one = grouped(['open', 'closed'])
    expect(drawnSeries('bar', one)).toBe(one)
    expect(drawnSeries('area-stacked', one)).toHaveLength(2)
  })
})

describe('a heatmap’s grid', () => {
  const cells = [
    { x: 'Mon', group: '09:00', y: 0 },
    { x: 'Tue', group: '09:00', y: 10 },
    { x: 'Mon', group: '10:00', y: 25 },
    { x: 'Tue', group: '10:00', y: 50 },
  ]

  it('holds its columns, rows and cells, and five equal steps between the least and the most', () => {
    const grid = gridOf([{ label: 'Orders', points: cells }])!
    expect(grid.columns).toEqual(['Mon', 'Tue'])
    expect(grid.rows).toEqual(['09:00', '10:00'])
    expect(grid.edges).toEqual([0, 10, 20, 30, 40, 50])
    expect(grid.cells.get(cellKey('10:00', 'Tue'))).toEqual({ value: 50, step: 4 })
    expect(grid.cells.get(cellKey('09:00', 'Tue'))).toEqual({ value: 10, step: 1 })
    expect(grid.cells.get(cellKey('09:00', 'Mon'))).toEqual({ value: 0, step: 0 })
  })

  it('is none without a grouped point, and draws one value throughout at the top step', () => {
    expect(gridOf([{ label: 'Orders', points: [{ x: 'Mon', y: 3 }] }])).toBeNull()
    expect(stepOf(7, 7, 7)).toBe(4)
  })
})

describe('a funnel’s stages', () => {
  it('runs largest first, each with its share of the first, at most eight, saying how many in all', () => {
    const steps = Array.from({ length: 10 }, (_unused, index) => ({ x: `S${index}`, y: (index + 1) * 10 }))
    const { stages, inAll } = funnelStages([{ label: 'Visitors', points: steps }])
    expect(stages).toHaveLength(8)
    expect(inAll).toBe(10)
    expect(stages[0]).toMatchObject({ label: 'S9', value: 100, share: '100%' })
    expect(stages[1]).toMatchObject({ label: 'S8', value: 90, share: '90%' })
  })
})
