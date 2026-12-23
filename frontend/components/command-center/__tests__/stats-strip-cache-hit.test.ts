/**
 * PRD-244 review — CACHE-HIT is wired to the analytics read, never "metric pending".
 * PRD-292 §4.9: the spend cards follow the page's period, so their window is said by the card (number-card.tsx), not
 * written into each line; the cards are built in stats-strip-cells.ts.
 */
import { describe, it, expect } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'

import { costCells } from '../stats-strip-cells'

const src = readFileSync(path.resolve(__dirname, '..', 'stats-strip-cells.ts'), 'utf8')

function cacheHit(summary: Record<string, number>) {
  return costCells({ data: { summary } }, null)[0]
}

describe('StatsStrip CACHE-HIT', () => {
  it('reads cacheShare and cacheReadTokens from the unified analytics summary', () => {
    expect(src).toContain('summary?.cacheShare')
    expect(src).toContain('summary?.cacheReadTokens')
    expect(src).not.toContain('metric pending')
    const cell = cacheHit({ totalRequests: 10, cacheShare: 0.42, cacheReadTokens: 12_000 })
    expect(cell.label).toBe('CACHE-HIT')
    expect(cell.value).toBe('42%')
    expect(cell.delta).toBe('12k tok cached')
    expect(cell.tone).toBe('ok')
  })
  it('the honest empties are named', () => {
    expect(cacheHit({ totalRequests: 10, cacheShare: 0 })).toMatchObject({ value: '0%', delta: 'no cached reads' })
    expect(cacheHit({ totalRequests: 0, cacheShare: 0 })).toMatchObject({ value: '—', delta: 'no requests' })
  })
  it('follows the page’s period', () => {
    expect(cacheHit({ totalRequests: 10, cacheShare: 0.42 }).window).toEqual({ follows: 'period' })
  })
})
