/**
 * PRD-300 US-210 — Columns fall by the dashboard's own width: four to two below 848 px, three to one below 632 px,
 * two and four to one below 416 px; unmeasured, every child sits side by side.
 */
import { describe, expect, it } from 'vitest'

import { columnsFor } from '../columns-rule'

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
