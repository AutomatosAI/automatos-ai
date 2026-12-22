/**
 * PRD-315 2.21: a schedule is said in words, and a clock time names its zone when that is not the reader's own.
 * A pattern that cannot be said exactly is shown as it was written, never guessed at.
 */
import { describe, expect, it } from 'vitest'

import { scheduleInWords } from '../schedule-words'

const UTC = 'UTC'

describe('scheduleInWords', () => {
  it.each([
    ['* * * * *', 'Every minute'],
    ['*/15 * * * *', 'Every 15 minutes'],
    ['0 * * * *', 'Every hour'],
    ['30 * * * *', 'Every hour at 30 minutes past'],
    ['0 */2 * * *', 'Every 2 hours'],
    ['@hourly', 'Every hour'],
  ])('says %s as an interval: %s', (cron, words) => {
    expect(scheduleInWords(cron, UTC, UTC)).toBe(words)
  })

  it.each([
    ['0 9 * * *', 'Every day at 09:00'],
    ['0 9 * * 1-5', 'Weekdays at 09:00'],
    ['0 9 * * MON-FRI', 'Weekdays at 09:00'],
    ['0 10 * * 0,6', 'Weekends at 10:00'],
    ['15 8 * * 1,3,5', 'Mondays, Wednesdays and Fridays at 08:15'],
    ['0 9,17 * * *', 'Every day at 09:00 and 17:00'],
    ['0 8 1 * *', 'On the 1st of every month at 08:00'],
    ['0 8 22 * *', 'On the 22nd of every month at 08:00'],
    ['0 8 13 * *', 'On the 13th of every month at 08:00'],
    ['0 6 24 12 *', 'Every year on 24 December at 06:00'],
    ['@weekly', 'Sundays at 00:00'],
  ])('says %s as days and a time: %s', (cron, words) => {
    expect(scheduleInWords(cron, UTC, UTC)).toBe(words)
  })

  it('names the zone of a clock time only when the reader is somewhere else', () => {
    expect(scheduleInWords('0 9 * * *', 'Europe/Lisbon', 'Europe/Lisbon')).toBe('Every day at 09:00')
    expect(scheduleInWords('0 9 * * *', 'America/New_York', 'Europe/Lisbon')).toBe('Every day at 09:00, New York time')
    expect(scheduleInWords('0 9 * * *', 'Etc/UTC', 'Europe/Lisbon')).toBe('Every day at 09:00 UTC')
  })

  it('reads a schedule stored with no zone as UTC, which is what the server runs it in', () => {
    expect(scheduleInWords('0 9 * * *', null, 'Europe/Lisbon')).toBe('Every day at 09:00 UTC')
  })

  it('names no zone for an interval: it comes round the same everywhere', () => {
    expect(scheduleInWords('*/15 * * * *', UTC, 'Europe/Lisbon')).toBe('Every 15 minutes')
  })

  it.each(['*/7 * * * *', '0 9 1 * 1', '5-20 9 * * *', '0 9 * * 1#2', '0 0 9 * * *', 'every day', ''])(
    'leaves "%s" as it was written',
    (cron) => {
      expect(scheduleInWords(cron, UTC, UTC)).toBe(cron)
    },
  )
})
