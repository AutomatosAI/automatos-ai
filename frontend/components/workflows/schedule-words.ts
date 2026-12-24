/**
 * A Playbook's schedule in words (PRD-315 2.21): "Weekdays at 09:00", "Every 15 minutes", "On the 1st of every
 * month at 08:00". The server says the same schedules the same way (modules/tools/discovery/cron_when.py).
 *
 * A clock time names its zone when that is not the reader's own; a schedule stored without one runs in UTC. A
 * pattern this cannot say exactly is shown as it was written, never guessed at.
 */

const FIELD_COUNT = 5
const MINUTES_PER_HOUR = 60
const HOURS_PER_DAY = 24
const DAYS_PER_WEEK = 7
const SERVER_ZONE = 'UTC'
const UTC_NAMES: ReadonlySet<string> = new Set(['UTC', 'ETC/UTC', 'GMT', 'ETC/GMT', 'Z', 'ZULU', 'UNIVERSAL', 'ETC/UNIVERSAL'])

const DAYS = ['Sundays', 'Mondays', 'Tuesdays', 'Wednesdays', 'Thursdays', 'Fridays', 'Saturdays'] as const
const DAY_CODES = ['SUN', 'MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT'] as const
const MONTHS = [
  'January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December',
] as const
const WEEKDAYS = '1,2,3,4,5'
const WEEKEND = '0,6'

/** Cron's own names for common schedules. */
const NAMED: Readonly<Record<string, string>> = {
  '@hourly': '0 * * * *',
  '@daily': '0 0 * * *',
  '@midnight': '0 0 * * *',
  '@weekly': '0 0 * * 0',
  '@monthly': '0 0 1 * *',
  '@yearly': '0 0 1 1 *',
  '@annually': '0 0 1 1 *',
}

/** A plain number from `min` to `max`, or null for anything else (a list, a range, a step, a word). */
function numberIn(field: string, min: number, max: number): number | null {
  if (!/^\d{1,2}$/.test(field)) return null
  const value = Number(field)
  return value >= min && value <= max ? value : null
}

/** The N of a step ("*" over N) that comes round evenly in `size`; null otherwise ("every 7 minutes" is not what 7 does). */
function evenStep(field: string, size: number): number | null {
  const step = /^\*\/(\d{1,2})$/.exec(field)
  const every = step ? Number(step[1]) : 0
  return every > 0 && size % every === 0 ? every : null
}

function twoDigits(value: number): string {
  return String(value).padStart(2, '0')
}

/** "a", "a and b", "a, b and c". */
function inWords(parts: readonly string[]): string {
  return parts.length < 2 ? parts.join('') : `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}`
}

/** The day a weekday field's word or number names: 0 to 6 from Sunday (7 stays 7, so a range may end on it). */
function dayNumber(text: string): number | null {
  const named = DAY_CODES.indexOf(text.toUpperCase() as (typeof DAY_CODES)[number])
  return named >= 0 ? named : numberIn(text, 0, DAYS_PER_WEEK)
}

/** One part of a weekday field ("1", "MON-FRI") as its days, or null when it cannot be read. */
function daysOfPart(part: string): number[] | null {
  const [from, to, ...rest] = part.split('-').map(dayNumber)
  if (rest.length > 0 || from === null || from === undefined || to === null) return null
  if (to === undefined) return [from % DAYS_PER_WEEK]
  if (to < from) return null
  return Array.from({ length: to - from + 1 }, (_, step) => (from + step) % DAYS_PER_WEEK)
}

/** "Every day", "Weekdays", "Weekends", "Mondays and Fridays"; null when the field cannot be read. */
function daysInWords(field: string): string | null {
  if (field === '*' || field === '?') return 'Every day'
  const parts = field.split(',').map(daysOfPart)
  if (parts.some((part) => part === null)) return null
  const days = [...new Set(parts.flatMap((part) => part ?? []))].sort((a, b) => a - b)
  if (days.length === DAYS_PER_WEEK) return 'Every day'
  if (days.join(',') === WEEKDAYS) return 'Weekdays'
  if (days.join(',') === WEEKEND) return 'Weekends'
  return inWords(days.map((day) => DAYS[day]))
}

/** "1st", "22nd", "13th". */
function ordinal(day: number): string {
  const teen = day % 100 >= 11 && day % 100 <= 13
  const ending = teen ? 'th' : (['th', 'st', 'nd', 'rd'][day % 10] ?? 'th')
  return `${day}${ending}`
}

/** The days a schedule runs on, for one that runs at a clock time; null when it cannot be said. */
function whenInWords(day: string, month: string, weekday: string): string | null {
  const anyWeekday = weekday === '*' || weekday === '?'
  if ((day === '*' || day === '?') && month === '*') return daysInWords(weekday)
  const dayOfMonth = numberIn(day, 1, 31)
  if (dayOfMonth === null || !anyWeekday) return null
  if (month === '*') return `On the ${ordinal(dayOfMonth)} of every month`
  const monthOfYear = numberIn(month, 1, MONTHS.length)
  return monthOfYear === null ? null : `Every year on ${dayOfMonth} ${MONTHS[monthOfYear - 1]}`
}

/** "09:00", "09:00 and 17:00": the clock times of a minute and an hour field; null for steps and ranges. */
function timesInWords(minute: string, hour: string): string | null {
  const minuteOfHour = numberIn(minute, 0, MINUTES_PER_HOUR - 1)
  const hours = hour.split(',').map((part) => numberIn(part, 0, HOURS_PER_DAY - 1))
  if (minuteOfHour === null || hours.some((each) => each === null)) return null
  const inOrder = [...new Set(hours as number[])].sort((a, b) => a - b)
  return inWords(inOrder.map((each) => `${twoDigits(each)}:${twoDigits(minuteOfHour)}`))
}

/** A schedule that comes round within the day, every day: "Every 15 minutes", "Every hour", "Every 2 hours". */
function intervalInWords(minute: string, hour: string): string | null {
  if (hour === '*' && minute === '*') return 'Every minute'
  if (hour === '*') {
    const step = evenStep(minute, MINUTES_PER_HOUR)
    if (step !== null) return step === 1 ? 'Every minute' : `Every ${step} minutes`
  }
  const past = numberIn(minute, 0, MINUTES_PER_HOUR - 1)
  const every = hour === '*' ? 1 : evenStep(hour, HOURS_PER_DAY)
  if (past === null || every === null) return null
  const said = every === 1 ? 'Every hour' : `Every ${every} hours`
  return past === 0 ? said : `${said} at ${past} minutes past`
}

/** " UTC", ", Lisbon time", or nothing when the schedule runs in the reader's own zone. */
function zoneInWords(zone: string, readerZone: string): string {
  const isUtc = UTC_NAMES.has(zone.toUpperCase())
  if (zone === readerZone || (isUtc && UTC_NAMES.has(readerZone.toUpperCase()))) return ''
  if (isUtc) return ' UTC'
  const city = zone.split('/').pop() ?? zone
  return `, ${city.replace(/_/g, ' ')} time`
}

function ownZone(): string {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || SERVER_ZONE
}

/** `cron` in words, its zone named when it is not `readerZone` (the browser's own by default); `cron` itself when it cannot be said. */
export function scheduleInWords(cron: string, zone?: string | null, readerZone: string = ownZone()): string {
  const written = cron.trim()
  const fields = (NAMED[written.toLowerCase()] ?? written).split(/\s+/)
  if (fields.length !== FIELD_COUNT) return written
  const [minute, hour, day, month, weekday] = fields
  const everyDay = day === '*' && month === '*' && daysInWords(weekday) === 'Every day'
  const interval = everyDay ? intervalInWords(minute, hour) : null
  if (interval !== null) return interval
  const when = whenInWords(day, month, weekday)
  const times = timesInWords(minute, hour)
  return when !== null && times !== null ? `${when} at ${times}${zoneInWords(zone || SERVER_ZONE, readerZone)}` : written
}

/** A Playbook's timer as the server answers it (orchestrator/services/schedule_state.py). */
const STOPPED_WORDS: Readonly<Record<string, string>> = { off: 'Off', held: 'Held', unpaid: 'Unpaid' }

/** `time`, after the word for a timer that does not run; `time` alone for one that is on. */
export function timerLine(time: string, state?: string | null): string {
  const word = state ? STOPPED_WORDS[state] : undefined
  return word ? `${word} · ${time}` : time
}
