/** PRD-315 2.33, 3.5: money is rounded, a figure that could not be read is a dash, and a zero that was read is a zero. */
import { describe, expect, it } from 'vitest'

import { DASH, formatCount, formatMoney, formatPercent, formatUnitPrice, unlessUnread } from '../analytics-figures'

describe('formatMoney', () => {
  it.each([
    [6.84723419, '$6.85'],
    [1204, '$1,204.00'],
    [0, '$0.00'],
    [0.004, '<$0.01'],
    [0.01, '$0.01'],
  ])('writes %s as %s', (amount, text) => {
    expect(formatMoney(amount)).toBe(text)
  })
})

describe('formatUnitPrice', () => {
  it.each([
    [0.00419871, '$0.0042'],
    [0.15, '$0.15'],
    [0.00000042, '<$0.0001'],
    [0, '$0.00'],
  ])('writes %s as %s', (price, text) => {
    expect(formatUnitPrice(price)).toBe(text)
  })
})

describe('formatCount and formatPercent', () => {
  it('shorten a count and round a share', () => {
    expect([940, 1_234, 3_400_000].map((count) => formatCount(count))).toEqual(['940', '1.2K', '3.4M'])
    expect(formatPercent(81.6)).toBe('82%')
  })
})

describe('a figure that is not there', () => {
  it.each([formatMoney, formatUnitPrice, formatCount, formatPercent])('is a dash (%o)', (format) => {
    expect([null, undefined, Number.NaN].map((figure) => format(figure))).toEqual([DASH, DASH, DASH])
  })

  it('is a dash when its read failed, and the figure itself when it was read', () => {
    expect(unlessUnread(true, 0)).toBe(DASH)
    expect(unlessUnread(false, 0)).toBe(0)
    expect(unlessUnread(undefined, '$0.00')).toBe('$0.00')
  })
})
