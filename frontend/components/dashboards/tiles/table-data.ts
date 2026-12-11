/**
 * PRD-300 §5.2 (US-210) — a `Table`'s rows read for drawing. Rows are cut to the table's `limit`; each cell is
 * written by its column's format, as plain text; a column with a format is a column of figures, right-aligned in
 * mono. The footer says "Showing n of total", with the total the feed's shaped data gives, or "Showing n". Pure.
 */
import { TABLE_ROWS_MAX } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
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

/** One cell as text, by its column's format; nothing for a missing cell. */
export function cellText(row: Fields, column: TableColumn): string {
  return formatValue(row[column.key], column.format)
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
