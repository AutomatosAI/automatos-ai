import { describe, expect, it } from 'vitest'

import { formatCategoryTick, rightMarginOf, yAxisWidthOf } from '../chart-cartesian'
import type { ChartSeries } from '../chart-data'

describe('CartesianChart axis & label sizing (PRD-312 Wave 1)', () => {
  it('shortens ISO-8601 timestamps to HH:MM within 24h and D Mon HH:MM across days', () => {
    // 23:08 on 21 December where the reader is (PRD-315 2.10), as the server writes that moment.
    const moment = new Date(2026, 11, 21, 23, 8, 55, 262).toISOString().replace('Z', '000+00:00')
    expect(formatCategoryTick(moment, false)).toBe('23:08')
    expect(formatCategoryTick(moment, true)).toBe('21 Dec 23:08')
    expect(formatCategoryTick('2026-12-21', false)).toBe('2026-12-21')
    expect(formatCategoryTick('Researcher', false)).toBe('Researcher')
  })

  it('expands Y-axis width for currency ticks so US$ prefixes do not clip', () => {
    const series: ChartSeries[] = [
      { label: 'Spend', points: [{ x: '2026-12-21', y: 0.14 }] },
    ]
    const width = yAxisWidthOf(series, { style: 'currency', currency: 'USD', digits: 2 })
    expect(width).toBeGreaterThanOrEqual(60)
  })

  it('expands right margin for line series labels like automatos-api while keeping bars compact', () => {
    const series: ChartSeries[] = [
      { label: 'automatos-api', points: [{ x: '23:00', y: 500 }] },
    ]
    const right = rightMarginOf('line', series, 800)
    expect(right).toBeGreaterThanOrEqual(90)
    expect(right).toBeLessThanOrEqual(112)
    expect(rightMarginOf('bar', series, 800)).toBe(12)
  })
})
