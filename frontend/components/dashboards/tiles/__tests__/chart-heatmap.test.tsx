/**
 * PRD-300, more chart kinds (14 Dec 2026) — a heatmap colours its cells on one hue, `chart-1` at five stepped alphas
 * over the card (ruling 8: theme tokens by meaning, never a hex), carries no text in a cell, names its steps' edges in
 * its scale, shows a readout under the pointer, keeps the newest DATE columns that fit a narrow tile, and keeps every
 * other column (weekdays, hours), narrowing its cells, then scrolling sideways.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { HEATMAP_SCROLLS, cellTitle } from '@/lib/dashboards/labels-chart-view'

import { RAMP_ALPHAS, rampStep } from '../chart-colours'
import { gridOf } from '../chart-folds'
import { HeatmapChart } from '../chart-heatmap'
import { CELL_FLOOR_WIDTH, CELL_MIN_WIDTH, columnFit } from '../chart-heatmap-fit'

const HEX = /#[0-9a-f]{3,8}\b/i
const DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
const GRID = gridOf([{
  label: 'Orders',
  points: DAYS.flatMap((x, day) => ['09:00', '10:00'].map((group, at) => ({ x, group, y: day * 10 + at * 5 }))),
}])!

afterEach(cleanup)

function cells(container: HTMLElement): readonly HTMLElement[] {
  return [...container.querySelectorAll<HTMLElement>('span.block')].filter((cell) => cell.style.height !== '')
}

describe('the heatmap’s colour', () => {
  it('steps chart-1 at five alphas, least to most, and never a hex', () => {
    expect(RAMP_ALPHAS.map((_alpha, step) => rampStep(step))).toEqual(RAMP_ALPHAS.map((alpha) => `hsl(var(--chart-1) / ${alpha})`))
    const { container } = render(<HeatmapChart grid={GRID} width={600} />)
    const fills = cells(container).map((cell) => cell.getAttribute('style') ?? '')
    expect(fills).toHaveLength(DAYS.length * 2)
    expect(fills.every((style) => style.includes('hsl(var(--chart-1) /'))).toBe(true)
    expect(container.innerHTML).not.toMatch(HEX)
  })

  it('writes no text in a cell, and the scale names the edges of its steps', () => {
    const { container } = render(<HeatmapChart grid={GRID} width={600} />)
    expect(cells(container).every((cell) => cell.textContent === '')).toBe(true)
    for (const edge of GRID.edges.map(String)) expect(screen.getAllByText(edge).length).toBeGreaterThan(0)
  })

  it('shows the readout of the cell under the pointer', () => {
    const { container } = render(<HeatmapChart grid={GRID} width={600} />)
    fireEvent.pointerMove(cells(container)[0])
    expect(screen.getByText(cellTitle('09:00', 'Mon'))).toBeInTheDocument()
    fireEvent.pointerLeave(cells(container)[0])
    expect(screen.queryByText(cellTitle('09:00', 'Mon'))).toBeNull()
  })
})

const OCTOBER = Array.from({ length: 31 }, (_unused, at) => `2026-10-${String(at + 1).padStart(2, '0')}`)
const HOURS = Array.from({ length: 24 }, (_unused, at) => `${String(at).padStart(2, '0')}:00`)

function gridAcross(columns: readonly string[]) {
  return gridOf([{ label: 'Orders', points: columns.flatMap((x, at) => ['North', 'South'].map((group, row) => ({ x, group, y: at + row }))) }])!
}

describe('the heatmap’s width', () => {
  it('draws every column at the usual width while unmeasured or wide', () => {
    expect(columnFit(OCTOBER, null)).toEqual({ shown: 31, cell: CELL_MIN_WIDTH, scrolls: false })
    expect(columnFit(HOURS, null)).toEqual({ shown: 24, cell: CELL_MIN_WIDTH, scrolls: false })
    expect(columnFit(OCTOBER, 1200)).toEqual({ shown: 31, cell: CELL_MIN_WIDTH, scrolls: false })
  })

  it('keeps the newest date columns that fit a narrow tile', () => {
    expect(columnFit(OCTOBER, 200)).toEqual({ shown: 11, cell: CELL_MIN_WIDTH, scrolls: false })
    const { container } = render(<HeatmapChart grid={gridAcross(OCTOBER.slice(0, 5))} width={90} />)
    expect(cells(container)).toHaveLength(2 * 3)
    expect(screen.getByText('2026-10-03')).toBeInTheDocument()
    expect(screen.queryByText('2026-10-01')).toBeNull()
    expect(screen.queryByRole('group')).toBeNull()
  })

  it('never cuts weekdays or hours: it narrows their cells to the floor, every column kept', () => {
    expect(columnFit(HOURS, 400)).toEqual({ shown: 24, cell: CELL_FLOOR_WIDTH, scrolls: false })
    const { container } = render(<HeatmapChart grid={GRID} width={90} />)
    expect(cells(container)).toHaveLength(2 * DAYS.length)
    expect(screen.getByText('Mon')).toBeInTheDocument()
    expect(screen.queryByRole('group')).toBeNull()
  })

  it('past the floor, keeps every hour and scrolls sideways inside the tile, reachable by Tab', () => {
    expect(columnFit(HOURS, 120)).toEqual({ shown: 24, cell: CELL_FLOOR_WIDTH, scrolls: true })
    const { container } = render(<HeatmapChart grid={gridAcross(HOURS)} width={120} />)
    expect(cells(container)).toHaveLength(2 * HOURS.length)
    const scroller = screen.getByRole('group', { name: HEATMAP_SCROLLS })
    expect(scroller.tabIndex).toBe(0)
    expect(scroller.className).toContain('overflow-x-auto')
    expect(screen.getByText('00:00')).toBeInTheDocument()
  })
})

describe('the heatmap’s scale', () => {
  it('lets each edge take the width it needs, with a gap between them', () => {
    const wide = gridOf([{ label: 'Revenue', points: [{ x: 'Mon', group: 'All', y: 1_250_000 }, { x: 'Tue', group: 'All', y: 9_875_000 }] }])!
    render(<HeatmapChart grid={wide} width={600} />)
    const edge = screen.getAllByText(/\d/).find((node) => node.closest('.flex-wrap') !== null) as HTMLElement
    expect(edge.className).toContain('whitespace-nowrap')
    expect(edge.closest('.flex-wrap')?.className).toContain('gap-x-2')
    expect(edge.parentElement?.className).not.toMatch(/\bw-9\b/)
  })
})
