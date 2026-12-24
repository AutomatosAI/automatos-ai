/**
 * When a schedule of the feed runs, for the calendar: a cron schedule's runs inside the window on screen, worked out
 * in the schedule's own timezone, and a heartbeat's active hours. The server's scheduler
 * (orchestrator/services/schedule_util.py) reads the same five fields the same way: 0 and 7 are both Sunday, and a run
 * must match every field. Pure: no React.
 */
import type { ScheduleRecurrence } from '@/hooks/use-activity-api'
import { wallInZone, zonedWallToIso } from '@/lib/social-time'

const MINUTE_MS = 60_000
const DAY_MS = 24 * 60 * MINUTE_MS
const DAYS_PER_WEEK = 7
const FIELD_COUNT = 5
/** What a schedule saved without a timezone runs in. */
const SERVER_ZONE = 'UTC'
/** A cron schedule that runs this often in a day, or more, is not laid out run by run: it would bury the grid. */
const FREQUENT_RUNS_A_DAY = 24

const MONTH_CODES = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'] as const
const DAY_CODES = ['sun', 'mon', 'tue', 'wed', 'thu', 'fri', 'sat'] as const

/** What a cron field may hold; `end` is where "*" and an open step stop. */
interface FieldRule {
  readonly min: number
  readonly max: number
  readonly end: number
  /** Names for the values, from `min` up. */
  readonly names?: readonly string[]
}

const MINUTE: FieldRule = { min: 0, max: 59, end: 59 }
const HOUR: FieldRule = { min: 0, max: 23, end: 23 }
const DAY: FieldRule = { min: 1, max: 31, end: 31 }
const MONTH: FieldRule = { min: 1, max: 12, end: 12, names: MONTH_CODES }
const WEEKDAY: FieldRule = { min: 0, max: DAYS_PER_WEEK, end: DAYS_PER_WEEK - 1, names: DAY_CODES }

interface CronTimes {
  /** The times it runs on a day, in minutes from midnight. */
  readonly times: readonly number[]
  readonly days: ReadonlySet<number>
  readonly months: ReadonlySet<number>
  /** 0 is Sunday. */
  readonly weekdays: ReadonlySet<number>
}

interface Span {
  readonly start: Date
  readonly end: Date
}

function valueIn(text: string, rule: FieldRule): number | null {
  const named = rule.names?.indexOf(text.toLowerCase()) ?? -1
  if (named >= 0) return named + rule.min
  if (!/^\d{1,2}$/.test(text)) return null
  const value = Number(text)
  return value >= rule.min && value <= rule.max ? value : null
}

/** The first and last value of "*", "5" or "1-5"; one value with a step after it runs to the field's end. */
function boundsOf(range: string, stepped: boolean, rule: FieldRule): readonly [number, number] | null {
  if (range === '*' || range === '?') return [rule.min, rule.end]
  const [from, to, ...rest] = range.split('-').map((text) => valueIn(text, rule))
  if (rest.length > 0 || from === null || to === null) return null
  const last = to === undefined ? (stepped ? rule.end : from) : to
  return last < from ? null : [from, last]
}

/** One part of a field ("*", "5", "1-5", "1-31/2") as its values, or null when it cannot be read. */
function valuesOfPart(part: string, rule: FieldRule): number[] | null {
  const read = /^([^/]+)(?:\/(\d{1,2}))?$/.exec(part)
  if (read === null) return null
  const stepped = read[2] !== undefined
  const step = stepped ? Number(read[2]) : 1
  const bounds = boundsOf(read[1], stepped, rule)
  if (bounds === null || step === 0) return null
  const [first, last] = bounds
  return Array.from({ length: Math.floor((last - first) / step) + 1 }, (_, at) => first + at * step)
}

function valuesOf(field: string, rule: FieldRule): readonly number[] | null {
  const parts = field.split(',').map((part) => valuesOfPart(part, rule))
  if (parts.some((part) => part === null)) return null
  return [...new Set(parts.flatMap((part) => part ?? []))].sort((a, b) => a - b)
}

/** A cron schedule read, or null when it is not one ("SLA deadline") or holds something this cannot read. */
function cronTimesOf(expression: string): CronTimes | null {
  const fields = expression.trim().split(/\s+/)
  if (fields.length !== FIELD_COUNT) return null
  const [minutes, hours, days, months, weekdays] = [MINUTE, HOUR, DAY, MONTH, WEEKDAY].map((rule, at) => valuesOf(fields[at], rule))
  if (!minutes || !hours || !days || !months || !weekdays) return null
  return {
    times: hours.flatMap((hour) => minutes.map((minute) => hour * 60 + minute)),
    days: new Set(days),
    months: new Set(months),
    weekdays: new Set(weekdays.map((day) => day % DAYS_PER_WEEK)),
  }
}

/** `zone` when the browser knows it, else the server's: a timezone it cannot read must not stop the calendar. */
function knownZone(zone: string | null | undefined): string {
  if (!zone) return SERVER_ZONE
  try {
    new Intl.DateTimeFormat('en-GB', { timeZone: zone })
    return zone
  } catch {
    return SERVER_ZONE
  }
}

/** The instant (ms) at which clocks in `zone` show the wall time `wallMs`, itself written as if it were UTC. */
function instantOf(wallMs: number, zone: string): number {
  if (zone === SERVER_ZONE) return wallMs
  return Date.parse(zonedWallToIso(new Date(wallMs).toISOString().slice(0, 16), zone))
}

/** The date in `zone` at `instant`, as the ms of its midnight written as if it were UTC. */
function dateIn(zone: string, instant: Date): number {
  return Date.parse(`${wallInZone(instant.toISOString(), zone).slice(0, 10)}T00:00:00Z`)
}

function runsOn(cron: CronTimes, date: number): boolean {
  const day = new Date(date)
  return cron.days.has(day.getUTCDate()) && cron.months.has(day.getUTCMonth() + 1) && cron.weekdays.has(day.getUTCDay())
}

/** The instants of a day's runs. A day of 24 hours is counted from its midnight; one on which clocks change, time by time. */
function runsOfDay(times: readonly number[], date: number, zone: string): readonly number[] {
  const midnight = instantOf(date, zone)
  if (instantOf(date + DAY_MS, zone) - midnight === DAY_MS) return times.map((time) => midnight + time * MINUTE_MS)
  return [...new Set(times.map((time) => instantOf(date + time * MINUTE_MS, zone)))]
}

/**
 * Every run of the cron schedule `expression` inside `span`, soonest first. Null when it cannot be read, or runs so
 * often that the calendar shows its next run alone.
 */
export function cronRuns(expression: string, zone: string | null | undefined, span: Span): readonly Date[] | null {
  const cron = cronTimesOf(expression)
  if (cron === null || cron.times.length >= FREQUENT_RUNS_A_DAY) return null
  const own = knownZone(zone)
  const first = dateIn(own, span.start)
  const count = Math.round((dateIn(own, span.end) - first) / DAY_MS) + 1
  return Array.from({ length: count }, (_, at) => first + at * DAY_MS)
    .filter((date) => runsOn(cron, date))
    .flatMap((date) => runsOfDay(cron.times, date, own))
    .filter((instant) => instant >= span.start.getTime() && instant <= span.end.getTime())
    .map((instant) => new Date(instant))
}

/** "09:30" as minutes from midnight; null for anything else. */
function minutesOf(clock: unknown): number | null {
  const read = typeof clock === 'string' ? /^(\d{1,2}):(\d{2})/.exec(clock) : null
  return read === null ? null : Number(read[1]) * 60 + Number(read[2])
}

/**
 * Whether a heartbeat runs at `at`: inside its active hours (`start` to `end`, both included, which may cross midnight,
 * on `days` counted from Monday), in its own timezone. A part that is missing or cannot be read limits nothing, as on
 * the server.
 */
export function inActiveHours(at: Date, recurrence: ScheduleRecurrence | undefined): boolean {
  const hours = recurrence?.active_hours
  if (!hours) return true
  const wall = wallInZone(at.toISOString(), knownZone(recurrence.timezone))
  const fromMonday = (new Date(`${wall}:00Z`).getUTCDay() + DAYS_PER_WEEK - 1) % DAYS_PER_WEEK
  if (Array.isArray(hours.days) && hours.days.length > 0 && !hours.days.includes(fromMonday)) return false
  const start = minutesOf(hours.start)
  const end = minutesOf(hours.end)
  const now = minutesOf(wall.slice(11))
  if (start === null || end === null || now === null) return true
  return start <= end ? now >= start && now <= end : now >= start || now <= end
}
