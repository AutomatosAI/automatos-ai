/**
 * PRD-300 US-230, US-231 — what a `List` and a `Progress` say, read before anything is drawn: a list's rows in words
 * (cut to its limit, a time as a day, a moment or its text) and a figure's share of its target, or why none is shown.
 */
import { describe, expect, it } from 'vitest'

import { dayWords, timeAt } from '@/lib/dashboards/format'
import { NO_FIGURE_YET, NO_TARGET, TARGET_NOT_ABOVE_ZERO } from '@/lib/dashboards/labels'

import { listRowsOf, timeWords } from '../list-data'
import { barFill, progressOf } from '../progress-data'
import { NOW } from './tile-fixtures'

describe('a list item’s time', () => {
  it('is a day for a date, a moment for a date and time, and its text otherwise', () => {
    expect(timeWords('2026-12-01', NOW)).toBe(dayWords('2026-12-01', NOW, { timeZone: 'UTC' }))
    expect(timeWords('2026-12-01', NOW)).not.toBe('2026-12-01')
    expect(timeWords('2026-12-10T09:30:00Z', NOW)).toBe(timeAt('2026-12-10T09:30:00Z', NOW))
    expect(timeWords('next Tuesday', NOW)).toBe('next Tuesday')
    expect(timeWords('2026-13', NOW)).toBe('2026-13')
    expect(timeWords(undefined, NOW)).toBe('')
  })
})

describe('a list’s rows', () => {
  it('keeps at most the limit, each part in words, empty for a part an item lacks', () => {
    const items = [{ title: 'One', status: 'Open' }, { title: 2 }, { title: 'Three' }]
    expect(listRowsOf(items, 2, NOW)).toEqual([
      { title: 'One', second: '', status: 'Open', time: '' },
      { title: '2', second: '', status: '', time: '' },
    ])
    expect(listRowsOf(items, undefined, NOW)).toHaveLength(3)
  })

  it('has no rows when the items are not a list', () => {
    expect(listRowsOf(undefined, 5, NOW)).toEqual([])
    expect(listRowsOf('not a list', 5, NOW)).toEqual([])
  })
})

describe('a figure against its target', () => {
  it('gives the share in whole per cent, and keeps a share over 100', () => {
    expect(progressOf(164, 200)).toEqual({ value: 164, target: 200, share: 82, why: null })
    expect(progressOf(130, 100).share).toBe(130)
    expect(progressOf(1, 3).share).toBe(33)
  })

  it('says why there is no share: no figure, no target, a target of zero or less', () => {
    expect(progressOf(undefined, 200)).toMatchObject({ share: null, why: NO_FIGURE_YET })
    expect(progressOf(12, undefined)).toMatchObject({ value: 12, share: null, why: NO_TARGET })
    expect(progressOf(12, 0)).toMatchObject({ target: 0, share: null, why: TARGET_NOT_ABOVE_ZERO })
    expect(progressOf(12, -5).why).toBe(TARGET_NOT_ABOVE_ZERO)
  })

  it('fills the bar to 100 at most and 0 at least', () => {
    expect(barFill(82)).toBe(82)
    expect(barFill(130)).toBe(100)
    expect(barFill(-20)).toBe(0)
  })
})
