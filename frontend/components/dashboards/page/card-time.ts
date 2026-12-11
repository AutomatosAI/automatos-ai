/**
 * PRD-300 (US-211) — the time at the foot of a dashboard's card, in the viewer's own time zone: "Changed today at
 * 14:02" or "Changed 9 Dec" for a dashboard that is shown; "Saved by Ana today at 16:20" for one whose first version
 * still waits (who saved it, as the server names them). Pure: the clock and the writing options are given.
 */
import { dayWords, timeAt, type WritingOptions } from '@/lib/dashboards/format'
import { changedWhen, savedByWhen } from '@/lib/dashboards/labels'
import type { DashboardListItem } from '@/lib/dashboards/types'

/** "today at 14:02" on the day itself, otherwise the day alone ("9 Dec"). */
export function whenWords(iso: string, now: Date, options: WritingOptions = {}): string {
  const today = dayWords(now.toISOString(), now, options)
  return dayWords(iso, now, options) === today ? timeAt(iso, now, options) : dayWords(iso, now, options)
}

/** The card's time line. */
export function cardTime(item: DashboardListItem, now: Date, options: WritingOptions = {}): string {
  const when = whenWords(item.updated_at, now, options)
  if (!item.shown) return savedByWhen(item.updated_by_name ?? item.created_by_name, when)
  return changedWhen(when)
}
