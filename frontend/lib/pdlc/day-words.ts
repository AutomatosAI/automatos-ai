/**
 * Days as a person says them, on the reader's own clock and calendar: today, yesterday, on Tuesday, on 19 December.
 * A day is a calendar day where the reader is, not 24 hours, so 23:59 last night is "yesterday" at 00:01.
 */
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'] as const
const WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'] as const
/** "On Tuesday" is this last Tuesday: from seven days back it would be today's own name. */
const NAMED_DAYS = 6
/** Up to here a day and month say which year they mean, even over the new year. */
const YEAR_IS_PLAIN_DAYS = 180
const EXACT_DAYS = 45
const MS_PER_DAY = 86_400_000
const WITHOUT_ZONE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$/

/** The server's times are UTC, also when they don't say so. */
function parsed(iso: string | null | undefined): Date | null {
  if (!iso) return null
  const text = iso.trim().replace(' ', 'T')
  const date = new Date(WITHOUT_ZONE.test(text) ? `${text}Z` : text)
  return Number.isNaN(date.getTime()) ? null : date
}

/** Whole calendar days from `date` to `now` where the reader is (a day a clock change made short is still one day). */
function daysAgo(date: Date, now: Date): number {
  const dayOf = (one: Date) => Date.UTC(one.getFullYear(), one.getMonth(), one.getDate())
  return Math.round((dayOf(now) - dayOf(date)) / MS_PER_DAY)
}

function yearIfNeeded(date: Date, now: Date, days: number): string {
  const plain = date.getFullYear() === now.getFullYear() || Math.abs(days) <= YEAR_IS_PLAIN_DAYS
  return plain ? '' : ` ${date.getFullYear()}`
}

function dayAndMonth(date: Date, now: Date, days: number): string {
  return `${date.getDate()} ${MONTHS[date.getMonth()]}${yearIfNeeded(date, now, days)}`
}

/** "today", "yesterday", "on Tuesday", "on 19 December"; null when there is no date to say. */
export function dayWords(iso: string | null | undefined, now: Date = new Date()): string | null {
  const date = parsed(iso)
  if (!date) return null
  const days = daysAgo(date, now)
  if (days === 0) return 'today'
  if (days === 1) return 'yesterday'
  if (days > 1 && days <= NAMED_DAYS) return `on ${WEEKDAYS[date.getDay()]}`
  return `on ${dayAndMonth(date, now, days)}`
}

/** `dayWords` and the time: "today at 09:41". */
export function dayAndTimeWords(iso: string | null | undefined, now: Date = new Date()): string | null {
  const date = parsed(iso)
  const day = dayWords(iso, now)
  if (!date || !day) return null
  const two = (n: number) => String(n).padStart(2, '0')
  return `${day} at ${two(date.getHours())}:${two(date.getMinutes())}`
}

/** For a list of things and when each changed: "Changed today", "Changed 12 December", "Changed in October". */
export function changedWords(iso: string | null | undefined, now: Date = new Date()): string | null {
  const date = parsed(iso)
  if (!date) return null
  const days = daysAgo(date, now)
  if (days > EXACT_DAYS) return `Changed in ${MONTHS[date.getMonth()]}${yearIfNeeded(date, now, days)}`
  return `Changed ${days < 0 || days > NAMED_DAYS ? dayAndMonth(date, now, days) : dayWords(iso, now)}`
}
