/**
 * PRD-315 2.8 — the org chart opens whole while its cards can be read at that size, and otherwise on the top of
 * the chart at a size they can be read at.
 */
import { describe, expect, it } from 'vitest'
import type { Node } from 'reactflow'

import { NODE_WIDTH, READABLE_ZOOM, openingViewport } from '../org-chart-view'

const FRAME = { width: 1150, height: 600 }

function card(id: string, x: number, y: number): Node {
  return { id, position: { x, y }, data: {} }
}

/** Where a card's middle lands on the screen. */
function middleOf(node: Node, view: { x: number; zoom: number }): number {
  return (node.position.x + NODE_WIDTH / 2) * view.zoom + view.x
}

describe('openingViewport', () => {
  it('shows a small chart whole, at its own size, in the middle', () => {
    const nodes = [card('1', 130, 0), card('2', 0, 180), card('3', 260, 180)]
    const view = openingViewport(nodes, [{ source: '1' }, { source: '1' }], FRAME)
    expect(view.zoom).toBe(1)
    expect(middleOf(nodes[0], view)).toBeCloseTo(FRAME.width / 2)
  })

  it('opens a wide chart at a readable size on its top agent, not squeezed to fit', () => {
    const reports = Array.from({ length: 30 }, (_, index) => card(String(index + 2), index * 260, 180))
    const top = card('1', 3770, 0)
    const view = openingViewport([top, ...reports], reports.map(() => ({ source: '1' })), FRAME)
    expect(view.zoom).toBe(READABLE_ZOOM)
    expect(middleOf(top, view)).toBeCloseTo(FRAME.width / 2)
    expect(view.y).toBeGreaterThan(0)
  })

  it('picks the top agent with the most reports when several stand at the top', () => {
    const nodes = [card('1', 0, 0), card('2', 5000, 0), ...Array.from({ length: 5 }, (_, i) => card(`r${i}`, 4500 + i * 260, 180))]
    const view = openingViewport(nodes, Array.from({ length: 5 }, () => ({ source: '2' })), FRAME)
    expect(middleOf(nodes[1], view)).toBeCloseTo(FRAME.width / 2)
  })

  it('stands on an empty chart', () => {
    expect(openingViewport([], [], FRAME)).toEqual({ x: 0, y: 0, zoom: 1 })
  })
})
