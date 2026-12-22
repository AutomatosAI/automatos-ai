/**
 * PRD-300 D23 (editing in place) — a dashboard lays its parts out by width. The root Stack and a Section draw their
 * children on a 12-column grid, each child spanning its width (full when it has none); a narrow dashboard draws a
 * quarter as a half, a third and two-thirds full, and every part full below 416 px; the children of a Columns stay
 * equal, whatever width they carry. Nothing is mocked but the browser's measuring: the library checks every message.
 */
import { cleanup, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { PageComponent } from '@/lib/dashboards/types'

import { SHOP, feedState, heading, row, sampleMessage, section, stat } from '../components-page/sample-parts'
import { NOW, drawn, fixClock } from './tile-fixtures'

fixClock()

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const FIGURES = ['f1', 'f2', 'f3', 'f4'] as const

function widthOf(part: PageComponent, width: string): PageComponent {
  return { ...part, width }
}

/** Four quarter figures, a third, a two-thirds and a half figure in a Section, a heading with no width, a row. */
function byWidth() {
  const figures = FIGURES.map((id) => widthOf(stat(id, `Figure ${id}`, id, { withChange: false }), 'quarter'))
  const parts = [
    ...figures,
    heading('title', 'By width'),
    section('group', 'In a section', ['third', 'two_thirds']),
    widthOf(stat('third', 'A third', 'third', { withChange: false }), 'third'),
    widthOf(stat('two_thirds', 'Two thirds', 'two_thirds', { withChange: false }), 'two-thirds'),
    widthOf(stat('half', 'A half', 'half', { withChange: false }), 'half'),
    row('pair', ['in_row_1', 'in_row_2']),
    widthOf(stat('in_row_1', 'In a row 1', 'in_row_1', { withChange: false }), 'quarter'),
    stat('in_row_2', 'In a row 2', 'in_row_2', { withChange: false }),
  ]
  const feeds = ['f1', 'f2', 'f3', 'f4', 'third', 'two_thirds', 'half', 'in_row_1', 'in_row_2']
  return sampleMessage(
    'sample_widths',
    [...FIGURES, 'title', 'group', 'half', 'pair'],
    parts,
    Object.fromEntries(feeds.map((id, index) => [id, feedState(NOW, { status: 'ok', source: SHOP, data: { value: index } })])),
  )
}

function measuredAt(width: number) {
  return class Measured {
    private readonly report: (entries: readonly { contentRect: { width: number } }[]) => void
    constructor(report: (entries: readonly { contentRect: { width: number } }[]) => void) {
      this.report = report
    }
    observe(): void {
      this.report([{ contentRect: { width } }])
    }
    unobserve(): void {}
    disconnect(): void {}
  }
}

async function spanOf(name: string): Promise<string | null> {
  const tile = await screen.findByRole('region', { name })
  return tile.closest('[data-span]')?.getAttribute('data-span') ?? null
}

async function spans(): Promise<Record<string, string | null>> {
  const names = ['Figure f1', 'A third', 'Two thirds', 'A half', 'In a section']
  const found = await Promise.all(names.map(async (name) => [name, await spanOf(name)] as const))
  return Object.fromEntries(found)
}

describe('a dashboard laid out by width', () => {
  it('draws the root and a section on a 12-column grid, each part spanning its width', async () => {
    const { container } = drawn(byWidth())
    await screen.findByRole('heading', { name: 'By width' })

    const grids = Array.from(container.querySelectorAll('[data-grid="parts"]'))
    expect(grids).toHaveLength(2)
    grids.forEach((grid) => expect(grid).toHaveClass('grid', 'grid-cols-12', 'gap-4'))
    expect(await spans()).toEqual({ 'Figure f1': '3', 'A third': '4', 'Two thirds': '8', 'A half': '6', 'In a section': '12' })
    const title = screen.getByRole('heading', { name: 'By width' })
    expect(title.closest('[data-span]')).toHaveAttribute('data-span', '12')
  })

  it('keeps the children of a Columns equal, with no place on the grid, whatever width they carry', async () => {
    drawn(byWidth())
    const inRow = await screen.findByRole('region', { name: 'In a row 1' })
    expect(inRow.closest('[data-columns]')).not.toBeNull()
    expect(inRow.closest('[data-columns]')?.querySelector('[data-span]')).toBeNull()
  })

  it('draws a quarter as a half at 700 px, as four columns fall to two', async () => {
    vi.stubGlobal('ResizeObserver', measuredAt(700))
    drawn(byWidth())
    await screen.findByRole('heading', { name: 'By width' })
    expect(await spans()).toEqual({ 'Figure f1': '6', 'A third': '4', 'Two thirds': '8', 'A half': '6', 'In a section': '12' })
  })

  it('draws a third and two-thirds full at 600 px, and every part full at 400 px', async () => {
    vi.stubGlobal('ResizeObserver', measuredAt(600))
    drawn(byWidth())
    await screen.findByRole('heading', { name: 'By width' })
    expect(await spans()).toEqual({ 'Figure f1': '6', 'A third': '12', 'Two thirds': '12', 'A half': '6', 'In a section': '12' })
    cleanup()

    vi.stubGlobal('ResizeObserver', measuredAt(400))
    drawn(byWidth())
    await screen.findByRole('heading', { name: 'By width' })
    expect(await spans()).toEqual({ 'Figure f1': '12', 'A third': '12', 'Two thirds': '12', 'A half': '12', 'In a section': '12' })
  })
})
