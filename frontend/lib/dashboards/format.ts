/**
 * PRD-300 §5.2 and §5.14 (US-209) — how a dashboard writes its figures and its times: a value in a tile's `format`,
 * a time relative to now ("2 min ago"), a time of day ("today at 14:02") and a refresh interval ("hourly"). Pure:
 * the clock, the language and the time zone are given, so a test fixes them.
 *
 * Two readings the format leaves open (docs/dashboards/_index.md names the styles, not their units): `percent` takes a
 * fraction, as `Intl` does (0.12 is 12%), and `duration` takes seconds.
 */
import type { FormatStyle } from '@/lib/a2ui/limits'
import {
  DAILY,
  HOURLY,
  JUST_NOW,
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

/** The language and time zone to write in; the browser's own when not given. */
export interface WritingOptions {
  readonly locale?: string
  readonly timeZone?: string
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
 * `value` written by `format`: a number through `Intl`, with its digits and its short form. A value that is not a
 * number is shown as it is (text as given, nothing for null or a list or an object).
 */
export function formatValue(value: unknown, format?: ValueFormat, options: WritingOptions = {}): string {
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

function calendarDay(date: Date, now: Date, options: WritingOptions): string {
  const sameYear = date.getUTCFullYear() === now.getUTCFullYear()
  return new Intl.DateTimeFormat(options.locale, {
    timeZone: options.timeZone,
    day: 'numeric',
    month: 'short',
    ...(sameYear ? {} : { year: 'numeric' }),
  }).format(date)
}

function readTime(iso: string): Date | null {
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? null : date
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
