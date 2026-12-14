/**
 * PRD-300, more chart kinds (14 Dec 2026) — a heatmap colours its cells on one hue, `chart-1` at five stepped alphas
 * over the card (ruling 8: theme tokens by meaning, never a hex), carries no text in a cell, names its steps' edges in
 * its scale, shows a readout under the pointer, and keeps the newest columns that fit a narrow tile.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { cellTitle } from '@/lib/dashboards/labels-chart-view'

import { RAMP_ALPHAS, rampStep } from '../chart-colours'
import { gridOf } from '../chart-folds'
import { HeatmapChart, columnsShown } from '../chart-heatmap'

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

describe('the heatmap’s width', () => {
  it('draws every column while unmeasured, and cuts to the newest on a narrow tile', () => {
    expect(columnsShown(31, null)).toBe(31)
    expect(columnsShown(31, 1200)).toBe(31)
    expect(columnsShown(31, 200)).toBe(11)
    const { container } = render(<HeatmapChart grid={GRID} width={90} />)
    expect(cells(container)).toHaveLength(2 * columnsShown(DAYS.length, 90))
    expect(screen.getByText('Wed')).toBeInTheDocument()
    expect(screen.queryByText('Mon')).toBeNull()
    expect(screen.queryByText('Tue')).toBeNull()
  })
})
