/** Days in the reader's own words, on the reader's own clock: around midnight, the new year and a clock change. */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { changedWords, dayAndTimeWords, dayWords } from '../day-words'

/** A moment where the reader is. */
function here(year: number, month: number, day: number, hour = 12, minute = 0): Date {
  return new Date(year, month - 1, day, hour, minute)
}

afterEach(() => vi.unstubAllEnvs())

describe('dayWords', () => {
  const now = here(2026, 12, 31, 9, 41)

  it.each([
    ['today', here(2026, 12, 31, 0, 0)],
    ['yesterday', here(2026, 12, 30, 23, 59)],
    ['on Tuesday', here(2026, 12, 29)],
    ['on Friday', here(2026, 12, 25)],
    // Seven days back is a Thursday, as today is: only its date can say which.
    ['on 24 December', here(2026, 12, 24)],
    ['on 19 December', here(2026, 12, 19)],
  ])('says %s', (words, date) => {
    expect(dayWords(date.toISOString(), now)).toBe(words)
  })

  it('counts calendar days, not hours: two minutes over midnight is yesterday', () => {
    expect(dayWords(here(2026, 12, 30, 23, 59).toISOString(), here(2026, 12, 31, 0, 1))).toBe('yesterday')
    expect(dayWords(here(2026, 12, 31, 0, 1).toISOString(), here(2026, 12, 31, 23, 59))).toBe('today')
  })

  it('says yesterday over the new year, and a year only for a day that would be read as another', () => {
    const newYear = here(2027, 1, 1, 0, 5)
    expect(dayWords(here(2026, 12, 31, 23, 55).toISOString(), newYear)).toBe('yesterday')
    expect(dayWords(here(2026, 12, 30).toISOString(), newYear)).toBe('on Wednesday')
    expect(dayWords(here(2026, 12, 19).toISOString(), newYear)).toBe('on 19 December')
    expect(dayWords(here(2026, 3, 3).toISOString(), newYear)).toBe('on 3 March 2026')
  })

  it("keeps the reader's day when the clocks change", () => {
    vi.stubEnv('TZ', 'Europe/Stockholm')
    // 29 March 2026 has 23 hours there, 25 October has 25.
    expect(dayWords('2026-03-28T22:30:00Z', new Date('2026-03-29T21:30:00Z'))).toBe('yesterday')
    expect(dayWords('2026-10-24T22:30:00Z', new Date('2026-10-25T22:30:00Z'))).toBe('today')
  })

  it("reads a time without a zone as the server's, and says it on the reader's clock", () => {
    vi.stubEnv('TZ', 'Europe/Stockholm')
    const atOne = new Date('2026-12-31T00:30:00Z')
    expect(dayAndTimeWords('2026-12-30T23:15:00', atOne)).toBe('today at 00:15')
    expect(dayAndTimeWords('2026-12-30 22:15:00.123456', atOne)).toBe('yesterday at 23:15')
  })

  it.each([null, undefined, '', 'soon'])('says nothing for %s', (none) => {
    expect(dayWords(none, now)).toBeNull()
    expect(dayAndTimeWords(none, now)).toBeNull()
    expect(changedWords(none, now)).toBeNull()
  })

  it('gives a day that has not come by its date', () => {
    expect(dayWords(here(2027, 1, 2).toISOString(), now)).toBe('on 2 January')
  })
})

describe('changedWords', () => {
  const now = here(2026, 12, 31)

  it.each([
    ['Changed today', here(2026, 12, 31, 1)],
    ['Changed on Tuesday', here(2026, 12, 29)],
    ['Changed 12 December', here(2026, 12, 12)],
    ['Changed in October', here(2026, 10, 3)],
    ['Changed in October 2025', here(2025, 10, 3)],
  ])('says %s', (words, date) => {
    expect(changedWords(date.toISOString(), now)).toBe(words)
  })
})
