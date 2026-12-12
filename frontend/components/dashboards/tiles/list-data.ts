/**
 * PRD-300 US-230 — a `List`'s items read for drawing. Items are cut to the list's `limit` as a `Table`'s rows are
 * (./table-data.ts `rowsToShow`), and each of an item's four parts is written as text: a table cell's value as the
 * `Table` writes it (text as given, a number by `Intl`, nothing for a missing part). A `time` that reads as a date
 * ("2026-12-10") is written as the dashboards write a day; one that reads as a date and a time
 * ("2026-12-10T09:00:00Z") as they write a moment; anything else is written as its text. Each item takes the tone
 * its status word has in the list's `tones` (D22, @/lib/dashboards/status-tones), or none. Pure: the clock is given.
 */
import { DAY_ZONE, dayWords, formatValue, readsAsDay, readsAsMoment, timeAt, type WritingOptions } from '@/lib/dashboards/format'
import type { StatusTone } from '@/lib/a2ui/limits'
import { toneOfStatus, type ToneEntry } from '@/lib/dashboards/status-tones'
import type { Fields } from '@/lib/described-pages/guards'

import { rowsToShow } from './table-data'

/** One item, every part as the words drawn ('' for a part the item does not have). */
export interface ListRow {
  readonly title: string
  readonly second: string
  readonly status: string
  readonly time: string
  /** The tone its status word has in the list's `tones`, or null: the neutral chip. */
  readonly tone: StatusTone | null
}

/** An item's `time` in words: the readers are @/lib/dashboards/format's, which a table's date formats use too. */
export function timeWords(value: unknown, now: Date, writing: WritingOptions = {}): string {
  if (readsAsDay(value)) return dayWords(value, now, { ...writing, timeZone: DAY_ZONE })
  if (readsAsMoment(value)) return timeAt(value, now, writing)
  return formatValue(value, undefined, writing)
}

function rowOf(item: Fields, now: Date, writing: WritingOptions, tones: readonly ToneEntry[]): ListRow {
  return {
    title: formatValue(item.title, undefined, writing),
    second: formatValue(item.second, undefined, writing),
    status: formatValue(item.status, undefined, writing),
    time: timeWords(item.time, now, writing),
    tone: toneOfStatus(item.status, tones),
  }
}

/** The items to draw, at most `limit`, each in words with its status's tone; none when `items` is not a list. */
export function listRowsOf(
  items: unknown,
  limit: number | undefined,
  now: Date,
  writing: WritingOptions = {},
  tones: readonly ToneEntry[] = [],
): readonly ListRow[] {
  return rowsToShow(items, limit).map((item) => rowOf(item, now, writing, tones))
}
