/**
 * The calendar's model (split out of calendar-tab.tsx, PRD-251 US-307): its layout
 * constants, what a day cell and an event are, and how a feed item becomes the
 * events a window shows (recurrence expansion). Pure: no React.
 */
import type { ScheduleItem } from '@/hooks/use-activity-api'
import { isDeadlineItem } from './calendar-actions'
import { cronRuns, inActiveHours } from './calendar-recurrence'
import { isSocialItem, socialChipLabel } from './calendar-social'

export type ViewMode = 'day' | 'week' | 'month'

export const HOUR_PX = 44
export const START_HR = 0
export const END_HR = 23
export const HOURS = Array.from({ length: END_HR - START_HR + 1 }, (_, i) => i + START_HR)
/** Smallest rendered event box: the time line plus the title line (28px
 *  clipped the title). The overlap layout uses the same floor, so two short
 *  events closer together than this share the column instead of drawing on
 *  top of each other. */
export const MIN_EVENT_PX = 38
export const MIN_EVENT_MIN = (MIN_EVENT_PX / HOUR_PX) * 60
/** Lanes a column can show legibly per view; a slot needing more becomes one
 *  stacked card with a submenu per member. */
export const MAX_LANES: Record<ViewMode, number> = { day: 6, week: 2, month: 1 }
/** Routines this frequent or more (heartbeats every 5/15/30/60 min) live in the
 *  always-on band ONLY. Plotted, an hourly heartbeat is 12+ blocks a day per
 *  agent and buries the one-off work the grid is for (2026-09-11). */
export const BAND_MAX_INTERVAL_MIN = 60
/** Next Up keeps an overdue deadline this long; after that it is the board's problem. */
export const NEXTUP_OVERDUE_MAX_MS = 7 * 24 * 60 * 60_000
/** Safety cap per item so a frequent routine can't run away across a month. */
export const MAX_OCCURRENCES = 200
export const ROUTINE_MIN_DUR_MIN = 15
export const ROUTINE_MAX_DUR_MIN = 45
export const RECURRING_DUR_MIN = 20
export const SINGLE_DUR_MIN = 15
export const OVERDUE_TONE = 'hsl(45 80% 55%)'
/** A paused scheduled task (PRD-266 D27): a grey border and a dimmed box, beside the word 'Paused'. */
export const PAUSED_TONE = 'hsl(var(--muted-foreground))'
export const PAUSED_OPACITY = 0.6


export interface DayCell {
  short: string
  iso: string
  n: number
  month: number
  today: boolean
  date: Date
}

export interface CalEvent {
  id: string
  hour: number
  min: number
  durMin: number
  name: string
  agent: string | null
  dayKey: string
  date: Date
  /** the feed item behind this occurrence — the event menu acts on it */
  item: ScheduleItem
  /** true when this event is a synthesised recurrence (not the literal next_run_at) */
  recurring?: boolean
  /** an SLA deadline (mission or board task), not a run */
  due?: boolean
}

export interface WindowSpan {
  start: Date
  end: Date
}

/**
 * Parse "Every 30m", "Every 8h", "Every 1d" → minutes. Returns null on
 * raw cron expressions (calendar-recurrence.ts reads those).
 */
export function parseIntervalMinutes(frequency: string | null | undefined): number | null {
  if (!frequency) return null
  const m = frequency.match(/every\s+(\d+)\s*(m|min|h|hr|d|day)/i)
  if (!m) return null
  const v = parseInt(m[1], 10)
  const u = m[2].toLowerCase()
  if (u.startsWith('m')) return v
  if (u.startsWith('h')) return v * 60
  if (u.startsWith('d')) return v * 1440
  return null
}

export function startOfWeek(d: Date): Date {
  const out = new Date(d)
  out.setHours(0, 0, 0, 0)
  out.setDate(out.getDate() - out.getDay())
  return out
}
export function startOfMonth(d: Date): Date {
  const out = new Date(d)
  out.setHours(0, 0, 0, 0)
  out.setDate(1)
  return out
}
export function startOfMonthGrid(d: Date): Date {
  return startOfWeek(startOfMonth(d))
}
export function addDays(d: Date, n: number): Date {
  const out = new Date(d)
  out.setDate(out.getDate() + n)
  return out
}

export function toDayCell(d: Date): DayCell {
  return {
    short: d.toLocaleDateString('en-GB', { weekday: 'short' }).toUpperCase(),
    iso: d.toISOString().slice(0, 10),
    n: d.getDate(),
    month: d.getMonth(),
    today: d.toDateString() === new Date().toDateString(),
    date: d,
  }
}

export function buildWeek(anchor: Date): DayCell[] {
  const sun = startOfWeek(anchor)
  return Array.from({ length: 7 }, (_, i) => toDayCell(addDays(sun, i)))
}

export function buildMonthGrid(anchor: Date): DayCell[] {
  const start = startOfMonthGrid(anchor)
  return Array.from({ length: 42 }, (_, i) => toDayCell(addDays(start, i)))
}

const DAY_MS = 24 * 60 * 60_000

/**
 * The shortest range of the feed that reaches `end`, the last moment on screen. The feed starts at now and offers 7,
 * 14 or 30 days; `daysUntil` reaches a period further away.
 */
export function rangeUntil(end: Date, now: Date = new Date()): '7d' | '14d' | '30d' {
  const days = (end.getTime() - now.getTime()) / DAY_MS
  if (days <= 7) return '7d'
  return days <= 14 ? '14d' : '30d'
}

const LONGEST_RANGE_DAYS = 30
/** The furthest ahead the feed looks (orchestrator/api/activity.py). */
const FURTHEST_DAYS = 366

/** The whole days from now to `end` when they are more than the longest range holds, else undefined. */
export function daysUntil(end: Date, now: Date = new Date()): number | undefined {
  const days = Math.ceil((end.getTime() - now.getTime()) / DAY_MS)
  return days > LONGEST_RANGE_DAYS ? Math.min(days, FURTHEST_DAYS) : undefined
}

/** Relative "in 12m / in 3h / in 2d" label for the Next Up list. */
export function formatNextRun(iso: string | null): string {
  if (!iso) return ''
  const ms = new Date(iso).getTime() - Date.now()
  if (Number.isNaN(ms)) return ''
  if (ms <= 0) return 'now'
  const mins = Math.round(ms / 60000)
  if (mins < 60) return `in ${mins}m`
  const hrs = Math.round(mins / 60)
  if (hrs < 24) return `in ${hrs}h`
  return `in ${Math.round(hrs / 24)}d`
}

export function occurrence(item: ScheduleItem, d: Date, durMin: number, recurring: boolean): CalEvent {
  return {
    id: `${item.id}-${d.getTime()}`,
    hour: d.getHours(),
    min: d.getMinutes(),
    durMin,
    name: item.name,
    agent: item.agent_name,
    dayKey: d.toDateString(),
    date: d,
    item,
    recurring,
    due: isDeadlineItem(item),
  }
}

/** [start, end] in ms — what the overlap layout compares. The end is the
 *  rendered box, never shorter than MIN_EVENT_MIN. */
export const eventSpan = (evt: CalEvent): [number, number] => [
  evt.date.getTime(),
  evt.date.getTime() + Math.max(evt.durMin, MIN_EVENT_MIN) * 60_000,
]

/** Walk an interval backwards and forwards from its anchor across the window. */
export function expandInterval(
  item: ScheduleItem,
  anchor: Date,
  intervalMin: number,
  span: WindowSpan,
  durMin: number,
): CalEvent[] {
  const out: CalEvent[] = []
  const step = intervalMin * 60_000
  let count = 0
  let t = anchor.getTime()
  while (t >= span.start.getTime() && count < MAX_OCCURRENCES) {
    if (t <= span.end.getTime()) {
      out.push(occurrence(item, new Date(t), durMin, true))
      count++
    }
    t -= step
  }
  t = anchor.getTime() + step
  while (t <= span.end.getTime() && count < MAX_OCCURRENCES) {
    if (t >= span.start.getTime()) {
      out.push(occurrence(item, new Date(t), durMin, true))
      count++
    }
    t += step
  }
  return out
}

/** Every occurrence of one feed item inside the window. */
export function expandItem(item: ScheduleItem, span: WindowSpan): CalEvent[] {
  if (item.type === 'routine') {
    // Structured recurrence from the feed — no string parsing. Routines at the
    // band cadence or faster live in the always-on band only; a routine with
    // no next run (outside its active hours for the whole horizon) has
    // nothing to place.
    const interval = item.recurrence?.interval_minutes ?? null
    if (interval === null || interval <= BAND_MAX_INTERVAL_MIN || !item.next_run_at) return []
    const dur = Math.min(Math.max(interval, ROUTINE_MIN_DUR_MIN), ROUTINE_MAX_DUR_MIN)
    return expandInterval(item, new Date(item.next_run_at), interval, span, dur).filter((evt) => inActiveHours(evt.date, item.recurrence))
  }

  const interval = parseIntervalMinutes(item.frequency)
  if (interval !== null && interval > 60) {
    const anchorDate = item.next_run_at ? new Date(item.next_run_at) : new Date()
    return expandInterval(item, anchorDate, interval, span, RECURRING_DUR_MIN)
  }

  // A cron schedule (a Playbook's, a recurring task's): every run in the window, in the schedule's own timezone.
  const runs = cronRuns(item.recurrence?.cron_expression ?? item.frequency, item.recurrence?.timezone, span)
  if (runs) return runs.map((at) => occurrence(item, at, RECURRING_DUR_MIN, true))

  // Single occurrence at next_run_at (one-shot tasks, SLA deadlines, a schedule that runs all day long).
  if (item.next_run_at) {
    const d = new Date(item.next_run_at)
    if (d >= span.start && d <= span.end) return [occurrence(item, d, SINGLE_DUR_MIN, false)]
  }
  return []
}

export const hhmm = (evt: CalEvent) =>
  `${String(evt.hour).padStart(2, '0')}:${String(evt.min).padStart(2, '0')}`

/** The event's time: a social post's in its own timezone (PRD-251 US-307), with where the
 * post stands until it is scheduled. */
export const timeLabel = (evt: CalEvent) => (isSocialItem(evt.item) ? socialChipLabel(evt.item) : hhmm(evt))
