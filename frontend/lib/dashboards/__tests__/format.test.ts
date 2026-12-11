/**
 * PRD-300 US-209 — figures, times and intervals in words, with the language and time zone fixed.
 *
 * PRD-300 D26 — the date and datetime styles draw a time written in ISO 8601 as its day, or its day and time of day,
 * in the reader's own time zone; a day with no time never moves a day; anything else is drawn as written.
 */
import { describe, expect, it } from 'vitest'

import { dayWords, everyWords, formatValue, relativeTime, timeAt } from '../format'

const GB = { locale: 'en-GB', timeZone: 'UTC' }

describe('formatValue', () => {
  it('writes a number, a currency and a per cent with their digits', () => {
    expect(formatValue(1234.5, { style: 'number', digits: 1 }, GB)).toBe('1,234.5')
    expect(formatValue(42.5, { style: 'currency', currency: 'EUR', digits: 2 }, GB)).toBe('€42.50')
    expect(formatValue(0.125, { style: 'percent', digits: 1 }, GB)).toBe('12.5%')
  })

  it('writes the short form when asked', () => {
    // 12 and the thousand sign, never "12,000". ICU editions differ on the sign's case for en-GB ("12K" or "12k").
    expect(formatValue(12000, { style: 'number', compact: true }, GB)).toMatch(/^12[Kk]$/)
  })

  it('writes a length of time in seconds in the unit that fits', () => {
    expect(formatValue(30, { style: 'duration' }, GB)).toBe('30 seconds')
    expect(formatValue(90, { style: 'duration' }, GB)).toBe('1.5 minutes')
    expect(formatValue(7200, { style: 'duration', digits: 0 }, GB)).toBe('2 hours')
  })

  it('shows a value that is not a number as it is', () => {
    expect(formatValue('1002', { style: 'number' }, GB)).toBe('1002')
    expect(formatValue(null, { style: 'number' }, GB)).toBe('')
    expect(formatValue({ a: 1 }, undefined, GB)).toBe('')
    expect(formatValue(7, undefined, GB)).toBe('7')
  })
})

describe('relativeTime', () => {
  const now = new Date('2026-12-10T12:00:00Z')

  it('says just now, minutes, hours and days, then the date', () => {
    expect(relativeTime('2026-12-10T11:59:30Z', now, GB)).toBe('just now')
    expect(relativeTime('2026-12-10T11:58:00Z', now, GB)).toBe('2 min ago')
    expect(relativeTime('2026-12-10T09:00:00Z', now, GB)).toBe('3 hours ago')
    expect(relativeTime('2026-12-07T12:00:00Z', now, GB)).toBe('3 days ago')
    expect(relativeTime('2026-11-01T12:00:00Z', now, GB)).toBe('1 Nov')
  })

  it('shows text that is no time as it is, and a time ahead of the clock as just now', () => {
    expect(relativeTime('soon', now, GB)).toBe('soon')
    expect(relativeTime('2026-12-10T12:05:00Z', now, GB)).toBe('just now')
  })
})

describe('timeAt', () => {
  const now = new Date('2026-12-10T15:00:00Z')

  it('says today, yesterday or the day, with the time', () => {
    expect(timeAt('2026-12-10T14:02:00Z', now, GB)).toBe('today at 14:02')
    expect(timeAt('2026-12-09T09:15:00Z', now, GB)).toBe('yesterday at 09:15')
    expect(timeAt('2026-12-03T14:02:00Z', now, GB)).toBe('on 3 Dec at 14:02')
  })
})

describe('everyWords', () => {
  it('names the interval', () => {
    expect(everyWords(300)).toBe('every 5 minutes')
    expect(everyWords(3600)).toBe('hourly')
    expect(everyWords(21600)).toBe('every 6 hours')
    expect(everyWords(86400)).toBe('daily')
    expect(everyWords(172800)).toBe('every 2 days')
    expect(everyWords(90)).toBe('every 90 seconds')
  })
})

describe('dayWords', () => {
  const now = new Date('2026-12-10T12:00:00Z')

  it('says the calendar day, with the year only when it is not this year', () => {
    expect(dayWords('2026-12-10T09:00:00Z', now, GB)).toBe('10 Dec')
    expect(dayWords('2025-11-03T09:00:00Z', now, GB)).toBe('3 Nov 2025')
    expect(dayWords('not a time', now, GB)).toBe('not a time')
  })
})

describe('formatValue with a date style', () => {
  const now = new Date('2026-12-10T12:00:00Z')
  const AZORES = { locale: 'en-GB', timeZone: 'Atlantic/Azores', now }

  it('draws a time as its day, or its day and time of day', () => {
    const made = '2026-12-07T09:00:21.660632+00:00'
    expect(formatValue(made, { style: 'date' }, { ...GB, now })).toBe('7 Dec')
    expect(formatValue(made, { style: 'datetime' }, { ...GB, now })).toBe('7 Dec, 09:00')
    expect(formatValue('2025-11-03T14:02:00Z', { style: 'datetime' }, { ...GB, now })).toBe('3 Nov 2025, 14:02')
  })

  it("draws the time in the reader's own time zone", () => {
    // Azores is one hour behind UTC in December: just past midnight in UTC is still the day before there.
    expect(formatValue('2026-12-07T00:30:00Z', { style: 'datetime' }, AZORES)).toBe('6 Dec, 23:30')
    expect(formatValue('2026-12-07T00:30:00Z', { style: 'date' }, AZORES)).toBe('6 Dec')
  })

  it('keeps a day with no time on that day in every time zone', () => {
    expect(formatValue('2026-12-07', { style: 'date' }, AZORES)).toBe('7 Dec')
    expect(formatValue('2026-12-07', { style: 'datetime' }, AZORES)).toBe('7 Dec')
  })

  it('draws a value that is not such a time as written', () => {
    expect(formatValue('next week', { style: 'date' }, { ...GB, now })).toBe('next week')
    expect(formatValue('2026-13-45', { style: 'datetime' }, { ...GB, now })).toBe('2026-13-45')
    expect(formatValue(1765000000, { style: 'datetime' }, { ...GB, now })).toBe('1765000000')
    expect(formatValue(null, { style: 'date' }, { ...GB, now })).toBe('')
  })
})

describe('a time with no zone', () => {
  const now = new Date('2026-12-10T12:00:00Z')
  const LISBON_SUMMER = { locale: 'en-GB', timeZone: 'Europe/Lisbon' }
  const AHEAD = { locale: 'en-GB', timeZone: 'Pacific/Auckland', now }

  it('is read as UTC, not as the browser’s local time, by the date styles and the list time alike', () => {
    expect(formatValue('2026-07-07T09:00:00', { style: 'datetime' }, { ...LISBON_SUMMER, now })).toBe('7 Jul, 10:00')
    expect(formatValue('2026-07-07 09:00', { style: 'datetime' }, { ...LISBON_SUMMER, now })).toBe('7 Jul, 10:00')
    expect(timeAt('2026-12-09T09:15:00', now, GB)).toBe('yesterday at 09:15')
    expect(relativeTime('2026-12-10T11:58:00', now, GB)).toBe('2 min ago')
  })

  it('reads one with a zone as that zone', () => {
    expect(formatValue('2026-07-07T09:00:00+02:00', { style: 'datetime' }, { ...GB, now })).toBe('7 Jul, 07:00')
  })

  it('decides this year in the zone the day is written in (the New Year edge)', () => {
    // 31 Dec 23:30 UTC is already 1 Jan 2027 in Auckland, and "now" is 1 Jan 2027 there too: the same year, no year shown.
    const edge = new Date('2026-12-31T23:30:00Z')
    expect(dayWords('2026-12-31T23:30:00Z', edge, AHEAD)).toBe('1 Jan')
    // Earlier that day in Auckland it is still 2026 there: another year from "now", so the year is shown.
    expect(dayWords('2026-12-30T10:00:00Z', edge, AHEAD)).toBe('30 Dec 2026')
  })
})
