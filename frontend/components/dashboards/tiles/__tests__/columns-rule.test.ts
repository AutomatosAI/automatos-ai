/**
 * PRD-300 US-210 — Columns fall by the dashboard's own width: four to two below 848 px, three to one below 632 px,
 * two and four to one below 416 px; unmeasured, every child sits side by side.
 *
 * PRD-300 D23 — a part's width falls by the same steps, so a row taken apart into widths falls as the row did: a
 * quarter takes a half below 848 px, a third and two-thirds the whole width below 632 px, every part below 416 px; a
 * half stays a half down to 416 px; a part without a width is full; unmeasured, each part keeps its own width.
 */
import { describe, expect, it } from 'vitest'

import { columnsFor, drawnWidth, spanFor } from '../columns-rule'

describe('columnsFor', () => {
  it('keeps every child side by side on a wide dashboard, and before it is measured', () => {
    expect(columnsFor(4, 1200)).toBe(4)
    expect(columnsFor(3, 900)).toBe(3)
    expect(columnsFor(2, 900)).toBe(2)
    expect(columnsFor(4, null)).toBe(4)
  })

  it('falls four to two below 848 px, and to one below 416 px', () => {
    expect(columnsFor(4, 848)).toBe(4)
    expect(columnsFor(4, 847)).toBe(2)
    expect(columnsFor(4, 416)).toBe(2)
    expect(columnsFor(4, 415)).toBe(1)
  })

  it('falls three to one below 632 px', () => {
    expect(columnsFor(3, 632)).toBe(3)
    expect(columnsFor(3, 631)).toBe(1)
  })

  it('falls two to one below 416 px only', () => {
    expect(columnsFor(2, 631)).toBe(2)
    expect(columnsFor(2, 416)).toBe(2)
    expect(columnsFor(2, 415)).toBe(1)
  })
})

describe('drawnWidth and spanFor', () => {
  it('keep each width on a wide dashboard and before it is measured, a part without one full', () => {
    expect(['quarter', 'third', 'half', 'two-thirds', 'full'].map((width) => spanFor(width as 'full', 1200))).toEqual([3, 4, 6, 8, 12])
    expect(spanFor('quarter', null)).toBe(3)
    expect(spanFor(undefined, 1200)).toBe(12)
    expect(drawnWidth(undefined, null)).toBe('full')
  })

  it('make a quarter a half below 848 px, as four columns fall to two', () => {
    expect(drawnWidth('quarter', 848)).toBe('quarter')
    expect(drawnWidth('quarter', 847)).toBe('half')
    expect(drawnWidth('quarter', 416)).toBe('half')
    expect(spanFor('quarter', 700)).toBe(6)
  })

  it('make a third and two-thirds full below 632 px, as three columns fall to one', () => {
    expect(drawnWidth('third', 632)).toBe('third')
    expect(drawnWidth('two-thirds', 632)).toBe('two-thirds')
    expect(drawnWidth('third', 631)).toBe('full')
    expect(drawnWidth('two-thirds', 631)).toBe('full')
  })

  it('keep a half down to 416 px, and make every part full below it', () => {
    expect(drawnWidth('half', 416)).toBe('half')
    for (const width of ['quarter', 'third', 'half', 'two-thirds'] as const) expect(spanFor(width, 415)).toBe(12)
  })
})
