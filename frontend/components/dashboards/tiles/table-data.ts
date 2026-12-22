/**
 * PRD-300 §5.2 (US-210) — a `Table`'s rows read for drawing. Rows are cut to the table's `limit`; each cell is
 * written by its column's format, as plain text; a column with a format is a column of figures, right-aligned in
 * mono. A column with no format whose every value is a moment ("2026-12-21T09:00:19.987835+00:00") is written as
 * "21 Dec, 09:00" (PRD-315 2.10); one cell that is any other text leaves the whole column as written. The footer says "Showing n of total", with the total the feed's shaped data gives, or "Showing n". Pure.
 */
import { TABLE_ROWS_MAX } from '@/lib/a2ui/limits'
import { MOMENT_FORMAT, formatValue, readsAsMoment, type ValueFormat } from '@/lib/dashboards/format'
import { showing } from '@/lib/dashboards/labels'
import { isFiniteNumber, isRecord, type Fields } from '@/lib/described-pages/guards'
import type { FeedData } from '@/lib/dashboards/types'

export interface TableColumn {
  readonly key: string
  readonly label: string
  readonly format?: ValueFormat
}

/** True for a column of figures: drawn right-aligned in mono. */
export function isFigureColumn(column: TableColumn): boolean {
  return column.format !== undefined
}

/** The rows to draw: the objects among `rows`, at most `limit`. */
export function rowsToShow(rows: unknown, limit: number | undefined): readonly Fields[] {
  if (!Array.isArray(rows)) return []
  return rows.filter(isRecord).slice(0, limit ?? TABLE_ROWS_MAX)
}

function isMissing(value: unknown): boolean {
  return value === null || value === undefined || value === ''
}

/** The keys of the columns of moments: no format, at least one value, and every value a moment. */
export function momentKeys(columns: readonly TableColumn[], rows: readonly Fields[]): ReadonlySet<string> {
  const isMoments = (key: string) => {
    const values = rows.map((row) => row[key]).filter((value) => !isMissing(value))
    return values.length > 0 && values.every(readsAsMoment)
  }
  return new Set(columns.filter((column) => !isFigureColumn(column) && isMoments(column.key)).map((column) => column.key))
}

/** One cell as text, by its column's format, or as a moment in one of the `moments` columns; nothing for a missing cell. */
export function cellText(row: Fields, column: TableColumn, moments: ReadonlySet<string>): string {
  return formatValue(row[column.key], moments.has(column.key) ? MOMENT_FORMAT : column.format)
}

/** How many rows the source holds in all, from the feed's shaped data, or null. */
export function totalOf(data: FeedData | null | undefined): number | null {
  const total = data?.total
  return isFiniteNumber(total) ? total : null
}

/** The table's footer. */
export function tableFooter(shown: number, data: FeedData | null | undefined): string {
  return showing(shown, totalOf(data))
}
