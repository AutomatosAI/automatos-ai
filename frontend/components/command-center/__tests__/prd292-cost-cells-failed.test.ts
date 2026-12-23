/**
 * PRD-292 §4.7 (US-205) — the spend cards' read answers zeros when its summary fails (the cost hook keeps the rest
 * of Analytics drawing), and says so with `summaryFailed`. The cards show a muted dash then, never "$0" or "0%".
 */
import { describe, expect, it } from 'vitest'

import { COSTS_HREF } from '../costs-link'
import { FAILED_VALUE } from '../number-card'
import { costCells } from '../stats-strip-cells'

const ZEROS = { summary: { totalCost: 0, totalRequests: 0, cacheShare: 0, cacheReadTokens: 0 }, costTrend: [] }

describe('the spend cards after a failed summary', () => {
  it('show a muted dash on both cards', () => {
    const cells = costCells({ data: { ...ZEROS, summaryFailed: true }, isError: false }, '/analytics')
    expect(cells.map((cell) => cell.value)).toEqual([FAILED_VALUE, FAILED_VALUE])
    expect(cells.every((cell) => cell.tone === 'muted')).toBe(true)
    // PRD-315 D7: the cost of a request opens Analytics on its costs.
    expect(cells.map((cell) => cell.href)).toEqual(['/analytics', COSTS_HREF])
  })

  it('read as before when the summary answered', () => {
    const cells = costCells({ data: { ...ZEROS, summaryFailed: false }, isError: false }, '/analytics')
    expect(cells.some((cell) => cell.value === FAILED_VALUE && cell.tone === 'muted' && cell.delta === 'not available')).toBe(false)
  })
})
