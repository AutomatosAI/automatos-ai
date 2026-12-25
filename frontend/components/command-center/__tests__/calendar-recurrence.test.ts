/**
 * The calendar draws a scheduled run on the days and at the time the scheduler runs it: every cron field counts, in
 * the schedule's own timezone, and a heartbeat keeps to its active hours. Every instant is asserted in UTC, so the
 * tests say the same whatever timezone they run in.
 */
import { describe, expect, it } from 'vitest'

import type { ScheduleItem, ScheduleRecurrence } from '@/hooks/use-activity-api'

import { HOURS, daysUntil, expandItem, rangeUntil } from '../calendar-model'
import { cronRuns, inActiveHours } from '../calendar-recurrence'

const span = (start: string, end: string) => ({ start: new Date(`${start}T00:00:00Z`), end: new Date(`${end}T23:59:59Z`) })
const WEEK = span('2026-12-13', '2026-12-19') // Sunday to Saturday
const isoOf = (runs: readonly Date[] | null) => runs?.map((run) => run.toISOString().slice(0, 16))

const recurrence = (more: Partial<ScheduleRecurrence>): ScheduleRecurrence => ({
  cron_expression: null, interval_minutes: null, timezone: 'UTC', active_hours: null, ...more,
})

const playbook = (cron: string, timezone = 'UTC'): ScheduleItem => ({
  id: 'recipe-4', playbook_id: 4, name: 'Digest', type: 'recipe', next_run_at: '2026-12-16T08:15:00+00:00', frequency: cron,
  agent_name: null, agent_id: null, recurrence: recurrence({ cron_expression: cron, timezone }),
})

const datesOf = (item: ScheduleItem, within = WEEK) => isoOf(expandItem(item, within).map((evt) => evt.date))

describe('a cron schedule on the calendar', () => {
  it('runs a monthly schedule on its day of the month only', () => {
    expect(datesOf(playbook('0 9 1 * *'), span('2026-11-01', '2026-12-12'))).toEqual(['2026-11-01T09:00', '2026-12-01T09:00'])
    expect(datesOf(playbook('0 9 1 * *'))).toEqual([])
  })

  it('runs a yearly schedule in its month only', () => {
    expect(datesOf(playbook('30 6 15 12 *'))).toEqual(['2026-12-15T06:30'])
    expect(datesOf(playbook('30 6 15 11 *'))).toEqual([])
  })

  it('runs at the clock time of its own timezone, summer and winter', () => {
    // Clocks in Lisbon go back on Sunday 25 October 2026.
    const runs = cronRuns('0 9 * * 0', 'Europe/Lisbon', span('2026-10-18', '2026-11-01'))
    expect(isoOf(runs)).toEqual(['2026-10-18T08:00', '2026-10-25T09:00', '2026-11-01T09:00'])
  })

  it('counts its days in its own timezone', () => {
    // Monday 08:00 in Tokyo is still Sunday in UTC.
    expect(datesOf(playbook('0 8 * * 1', 'Asia/Tokyo'))).toEqual(['2026-12-13T23:00'])
  })

  it('reads lists, ranges, steps, names and both numbers for Sunday', () => {
    expect(isoOf(cronRuns('0 9,17 * * MON-TUE', 'UTC', WEEK))).toEqual([
      '2026-12-14T09:00', '2026-12-14T17:00', '2026-12-15T09:00', '2026-12-15T17:00',
    ])
    expect(isoOf(cronRuns('0 9 */10 * *', 'UTC', span('2026-12-01', '2026-12-31')))).toEqual([
      '2026-12-01T09:00', '2026-12-11T09:00', '2026-12-21T09:00', '2026-12-31T09:00',
    ])
    expect(isoOf(cronRuns('0 9 * * 7', 'UTC', WEEK))).toEqual(['2026-12-13T09:00'])
    expect(cronRuns('0 9 * * 7', 'UTC', WEEK)).toEqual(cronRuns('0 9 * * 0', 'UTC', WEEK))
  })

  it('shows only the next run of one that runs all day long, and of one it cannot read', () => {
    for (const cron of ['*/15 * * * *', '0 * * * *', '0 9 L * *', '61 9 * * *']) {
      expect(cronRuns(cron, 'UTC', WEEK)).toBeNull()
      expect(datesOf(playbook(cron))).toEqual(['2026-12-16T08:15'])
    }
  })

  it('reads a missing or unknown timezone as UTC, as the server does', () => {
    for (const zone of [undefined, null, '', 'Nowhere/Here']) {
      expect(isoOf(cronRuns('0 9 * * 1', zone, WEEK))).toEqual(['2026-12-14T09:00'])
    }
  })
})

describe('a heartbeat on the calendar', () => {
  const heartbeat = (activeHours: Record<string, unknown> | null, timezone = 'UTC'): ScheduleItem => ({
    id: 'routine-2', name: 'Research Routine', type: 'routine', next_run_at: '2026-12-14T10:00:00Z', frequency: 'Every 4h',
    agent_name: 'Research', agent_id: 2, recurrence: recurrence({ interval_minutes: 240, active_hours: activeHours, timezone }),
  })
  const MONDAY = span('2026-12-14', '2026-12-14')
  const hoursOf = (item: ScheduleItem) => datesOf(item, MONDAY)?.map((iso) => iso.slice(11)).sort()

  it('is drawn inside its active hours only, in its own timezone', () => {
    expect(hoursOf(heartbeat(null))).toEqual(['02:00', '06:00', '10:00', '14:00', '18:00', '22:00'])
    // The last minute of its hours is one of them, as the server counts it.
    expect(hoursOf(heartbeat({ start: '08:00', end: '18:00' }))).toEqual(['10:00', '14:00', '18:00'])
    expect(hoursOf(heartbeat({ start: '08:00', end: '17:59' }))).toEqual(['10:00', '14:00'])
    // 08:00 to 18:00 in Tokyo is 23:00 to 09:00 in UTC.
    expect(hoursOf(heartbeat({ start: '08:00', end: '18:00' }, 'Asia/Tokyo'))).toEqual(['02:00', '06:00'])
  })

  it('keeps hours that cross midnight and the days it runs on, and a part it cannot read limits nothing', () => {
    const at = new Date('2026-12-14T02:00:00Z') // a Monday
    const within = (hours: Record<string, unknown>) => inActiveHours(at, recurrence({ active_hours: hours }))
    expect(within({ start: '22:00', end: '06:00' })).toBe(true)
    expect(within({ start: '22:00', end: '02:00' })).toBe(true)
    expect(within({ start: '22:00', end: '01:00' })).toBe(false)
    expect(within({ days: [0] })).toBe(true)
    expect(within({ days: [5, 6] })).toBe(false)
    expect(within({ start: 'morning', end: '01:00' })).toBe(true)
  })
})

describe('the calendar’s grid and its feed', () => {
  it('has a row for every hour, the last one included', () => {
    expect(HOURS).toHaveLength(24)
    expect(HOURS[23]).toBe(23)
  })

  it('asks for the shortest range that reaches the end of the period on screen', () => {
    const now = new Date('2026-12-14T12:00:00Z')
    expect(rangeUntil(new Date('2026-12-19T23:59:59Z'), now)).toBe('7d')
    expect(rangeUntil(new Date('2026-12-26T23:59:59Z'), now)).toBe('14d')
    expect(rangeUntil(new Date('2027-01-02T23:59:59Z'), now)).toBe('30d')
    expect(rangeUntil(new Date('2026-12-05T23:59:59Z'), now)).toBe('7d')
  })

  it('counts the days to a period past the longest range, up to the furthest the feed looks', () => {
    const now = new Date('2026-12-14T12:00:00Z')
    expect(daysUntil(new Date('2027-01-13T12:00:00Z'), now)).toBeUndefined()
    expect(daysUntil(new Date('2027-01-13T23:59:59Z'), now)).toBe(31)
    expect(daysUntil(new Date('2026-12-05T23:59:59Z'), now)).toBeUndefined()
    expect(daysUntil(new Date('2028-06-01T00:00:00Z'), now)).toBe(366)
  })
})
