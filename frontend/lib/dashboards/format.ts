/**
 * PRD-300 §5.2 and §5.14 (US-209) — how a dashboard writes its figures and its times: a value in a tile's `format`,
 * a time relative to now ("2 min ago"), a time of day ("today at 14:02") and a refresh interval ("hourly"). Pure:
 * the clock, the language and the time zone are given, so a test fixes them.
 *
 * Two readings the format leaves open (docs/dashboards/_index.md names the styles, not their units): `percent` takes a
 * fraction, as `Intl` does (0.12 is 12%), and `duration` takes seconds.
 *
 * `date` and `datetime` (PRD-300 D26, editing in place): a time written in ISO 8601 is drawn as its day ("7 Dec"), or
 * its day and its hours and minutes ("7 Dec, 09:00"), in the reader's time zone and language. A date with no time of
 * day is the same day everywhere, so it is read and written in UTC and never moves a day. The readers are the ones a
 * `List` item's time has always used (`readsAsDay`, `readsAsMoment`), moved here so both write a time the same way.
 * Anything that does not read as such a time (a number among them) is drawn as written.
 */
import type { FormatStyle } from '@/lib/a2ui/limits'
import {
  DAILY,
  HOURLY,
  JUST_NOW,
  dayAndTime,
  daysAgo,
  everyDays,
  everyHours,
  everyMinutes,
  everySeconds,
  hoursAgo,
  minutesAgo,
  onDayAt,
  todayAt,
  yesterdayAt,
} from './labels'

/** A tile's `format`, as the catalogue holds it. */
export interface ValueFormat {
  readonly style: FormatStyle
  readonly currency?: string
  readonly digits?: number
  readonly compact?: boolean
}

/** The language and time zone to write in; the browser's own when not given. `now` decides whether a day needs its year. */
export interface WritingOptions {
  readonly locale?: string
  readonly timeZone?: string
  readonly now?: Date
}

const SECOND_MS = 1000
const MINUTE = 60
const HOUR = 3600
const DAY = 86400
const RECENT_DAYS = 7
/** Places after the point when the format gives none: a duration in a larger unit keeps one. */
const DURATION_DIGITS = 1
/** Writes a calendar day as YYYY-MM-DD in any time zone, so two days compare as text. */
const DAY_KEY_LOCALE = 'en-CA'
/** A calendar day, as the server writes one. */
const DATE_ONLY = /^\d{4}-\d{2}-\d{2}$/
/** A day and a time of day, with or without seconds, fractions and a zone. */
const DATE_AND_TIME = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$/
/** A day and a time with no zone: the platform's times are UTC, so it is read as UTC, not as the reader's local time. */
const NO_ZONE = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$/
/** A day with no time is the same day everywhere: read and written in UTC, so it never moves a day. */
export const DAY_ZONE = 'UTC'
const DATE_STYLES: ReadonlySet<string> = new Set(['date', 'datetime'])
/** How a moment is written when nothing says how: "21 Dec, 09:00" (PRD-315 2.10). */
export const MOMENT_FORMAT: ValueFormat = Object.freeze({ style: 'datetime' })

type DurationUnit = 'second' | 'minute' | 'hour' | 'day'

function durationParts(seconds: number): { readonly amount: number; readonly unit: DurationUnit } {
  const size = Math.abs(seconds)
  if (size < MINUTE) return { amount: seconds, unit: 'second' }
  if (size < HOUR) return { amount: seconds / MINUTE, unit: 'minute' }
  if (size < DAY) return { amount: seconds / HOUR, unit: 'hour' }
  return { amount: seconds / DAY, unit: 'day' }
}

function numberOptions(format: ValueFormat): Intl.NumberFormatOptions {
  const digits = format.digits === undefined ? {} : { minimumFractionDigits: format.digits, maximumFractionDigits: format.digits }
  const compact: Intl.NumberFormatOptions = format.compact === true ? { notation: 'compact' } : {}
  if (format.style === 'currency') return { ...compact, ...digits, style: 'currency', currency: format.currency }
  if (format.style === 'percent') return { ...compact, ...digits, style: 'percent' }
  return { ...compact, ...digits }
}

function writeDuration(seconds: number, format: ValueFormat, locale: string | undefined): string {
  const { amount, unit } = durationParts(seconds)
  const digits = format.digits ?? (unit === 'second' ? 0 : DURATION_DIGITS)
  return new Intl.NumberFormat(locale, {
    style: 'unit',
    unit,
    unitDisplay: format.compact === true ? 'narrow' : 'long',
    maximumFractionDigits: digits,
  }).format(amount)
}

/**
 * `value` written by `format`: a number through `Intl`, with its digits and its short form; a time by `date` or
 * `datetime` (`dateValue`). A value that is not a number is shown as it is (text as given, nothing for null or a list
 * or an object).
 */
export function formatValue(value: unknown, format?: ValueFormat, options: WritingOptions = {}): string {
  if (format !== undefined && DATE_STYLES.has(format.style)) return dateValue(value, format.style === 'datetime', options)
  if (typeof value === 'string') return value
  if (typeof value === 'boolean') return String(value)
  if (typeof value !== 'number' || !Number.isFinite(value)) return ''
  if (format === undefined) return new Intl.NumberFormat(options.locale).format(value)
  if (format.style === 'duration') return writeDuration(value, format, options.locale)
  return new Intl.NumberFormat(options.locale, numberOptions(format)).format(value)
}

function dayKey(date: Date, timeZone: string | undefined): string {
  return new Intl.DateTimeFormat(DAY_KEY_LOCALE, { timeZone, year: 'numeric', month: '2-digit', day: '2-digit' })
    .format(date)
}

function timeOfDay(date: Date, options: WritingOptions): string {
  return new Intl.DateTimeFormat(options.locale, { timeZone: options.timeZone, hour: '2-digit', minute: '2-digit' })
    .format(date)
}

/** The year a moment falls in, in `timeZone`: the zone the day is written in. */
function yearIn(date: Date, timeZone: string | undefined): string {
  return new Intl.DateTimeFormat(DAY_KEY_LOCALE, { timeZone, year: 'numeric' }).format(date)
}

function calendarDay(date: Date, now: Date, options: WritingOptions): string {
  const sameYear = yearIn(date, options.timeZone) === yearIn(now, options.timeZone)
  return new Intl.DateTimeFormat(options.locale, {
    timeZone: options.timeZone,
    day: 'numeric',
    month: 'short',
    ...(sameYear ? {} : { year: 'numeric' }),
  }).format(date)
}

function readTime(iso: string): Date | null {
  const date = new Date(NO_ZONE.test(iso) ? `${iso.replace(' ', 'T')}Z` : iso)
  return Number.isNaN(date.getTime()) ? null : date
}

/** True for text that is a calendar day with no time, as "2026-12-10". */
export function readsAsDay(value: unknown): value is string {
  return typeof value === 'string' && DATE_ONLY.test(value) && readTime(value) !== null
}

/** True for text that is a day and a time of day, as "2026-12-07T09:00:21.660632+00:00". */
export function readsAsMoment(value: unknown): value is string {
  return typeof value === 'string' && DATE_AND_TIME.test(value) && readTime(value) !== null
}

/** The format a lone value is written by: its own, or `MOMENT_FORMAT` for a moment that came with none. */
export function formatFor(value: unknown, format?: ValueFormat): ValueFormat | undefined {
  return format === undefined && readsAsMoment(value) ? MOMENT_FORMAT : format
}

/** What a value is written as when a date style cannot read it: text as given, a number as its digits, else nothing. */
function asWritten(value: unknown): string {
  if (typeof value === 'string') return value
  return typeof value === 'number' || typeof value === 'boolean' ? String(value) : ''
}

/**
 * A time by the `date` style ("7 Dec", with the year when it is not this year) or, with `withTime`, the `datetime`
 * style ("7 Dec, 09:00"). A day with no time stays that day in every time zone; anything else is drawn as written.
 */
export function dateValue(value: unknown, withTime: boolean, options: WritingOptions = {}): string {
  const now = options.now ?? new Date()
  if (readsAsDay(value)) return dayWords(value, now, { ...options, timeZone: DAY_ZONE })
  if (!readsAsMoment(value)) return asWritten(value)
  const date = readTime(value) as Date
  const day = calendarDay(date, now, options)
  return withTime ? dayAndTime(day, timeOfDay(date, options)) : day
}

/** "just now", "2 min ago", "3 hours ago", "3 days ago", then the date ("3 Dec"). Text that is no time is shown as it is. */
export function relativeTime(iso: string, now: Date, options: WritingOptions = {}): string {
  const date = readTime(iso)
  if (date === null) return iso
  const seconds = Math.floor((now.getTime() - date.getTime()) / SECOND_MS)
  if (seconds < MINUTE) return JUST_NOW
  if (seconds < HOUR) return minutesAgo(Math.floor(seconds / MINUTE))
  if (seconds < DAY) return hoursAgo(Math.floor(seconds / HOUR))
  if (seconds < DAY * RECENT_DAYS) return daysAgo(Math.floor(seconds / DAY))
  return calendarDay(date, now, options)
}

/** "today at 14:02", "yesterday at 09:15", "on 3 Dec at 14:02". Text that is no time is shown as it is. */
export function timeAt(iso: string, now: Date, options: WritingOptions = {}): string {
  const date = readTime(iso)
  if (date === null) return iso
  const time = timeOfDay(date, options)
  const day = dayKey(date, options.timeZone)
  if (day === dayKey(now, options.timeZone)) return todayAt(time)
  if (day === dayKey(new Date(now.getTime() - DAY * SECOND_MS), options.timeZone)) return yesterdayAt(time)
  return onDayAt(calendarDay(date, now, options), time)
}

/** The calendar day of a time: "10 Dec" (with the year when it is not this year). Text that is no time is shown as it is. */
export function dayWords(iso: string, now: Date, options: WritingOptions = {}): string {
  const date = readTime(iso)
  return date === null ? iso : calendarDay(date, now, options)
}

/** A refresh interval in words:"every 5 minutes", "hourly", "every 6 hours", "daily", "every 2 days". */
export function everyWords(seconds: number): string {
  if (seconds === HOUR) return HOURLY
  if (seconds === DAY) return DAILY
  if (seconds % DAY === 0) return everyDays(seconds / DAY)
  if (seconds % HOUR === 0) return everyHours(seconds / HOUR)
  if (seconds % MINUTE === 0) return everyMinutes(seconds / MINUTE)
  return everySeconds(seconds)
}
