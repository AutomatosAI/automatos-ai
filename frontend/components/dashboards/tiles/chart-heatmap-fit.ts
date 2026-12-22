/**
 * PRD-300, more chart kinds (14 Dec 2026) — how a heatmap's columns fit its tile. Pure.
 *
 * - Columns that are dates (a day, or a day and a time) keep the newest that fit at the usual cell width, and the
 *   chart's footer says how many it shows: the oldest days are the ones a narrow tile can lose.
 * - Any other columns (weekdays, hours of the day, categories) are never cut by recency: the cells narrow down to a
 *   named floor so that every column fits, and if they still do not, every column is kept at the floor and the grid
 *   scrolls sideways inside the tile.
 * - Unmeasured, every column is drawn at the usual width.
 */
import { readsAsDay, readsAsMoment } from '@/lib/dashboards/format'

import type { PointKey } from './chart-data'
import { NARROW_UNDER, SURFACE_GAP } from './chart-marks'

/** The usual narrowest cell, and the floor other columns narrow to before the grid scrolls. */
export const CELL_MIN_WIDTH = 12
export const CELL_FLOOR_WIDTH = 6
/** The row names' column: wider from medium width up. */
const ROW_LABEL_WIDE = 72
const ROW_LABEL_NARROW = 48

export interface ColumnFit {
  /** How many columns are drawn: the newest of date columns, every other column. */
  readonly shown: number
  /** The narrowest a cell is drawn. */
  readonly cell: number
  /** True when every column is kept at the floor and the grid scrolls sideways. */
  readonly scrolls: boolean
}

/** The row names' column width. */
export function rowLabelWidth(width: number | null): number {
  return width !== null && width < NARROW_UNDER ? ROW_LABEL_NARROW : ROW_LABEL_WIDE
}

/** True when every column is a date. */
export function areDates(columns: readonly PointKey[]): boolean {
  return columns.length > 0 && columns.every((column) => readsAsDay(column) || readsAsMoment(column))
}

/** How many cells `cell` px wide fit beside the row names in a tile `width` wide. */
function fitsAt(width: number, cell: number): number {
  return Math.floor((width - rowLabelWidth(width) + SURFACE_GAP) / (cell + SURFACE_GAP))
}

/** How a heatmap's columns fit a tile `width` wide (module docstring). */
export function columnFit(columns: readonly PointKey[], width: number | null): ColumnFit {
  const total = columns.length
  if (width === null || fitsAt(width, CELL_MIN_WIDTH) >= total) return { shown: total, cell: CELL_MIN_WIDTH, scrolls: false }
  if (areDates(columns)) return { shown: Math.max(fitsAt(width, CELL_MIN_WIDTH), 1), cell: CELL_MIN_WIDTH, scrolls: false }
  return { shown: total, cell: CELL_FLOOR_WIDTH, scrolls: fitsAt(width, CELL_FLOOR_WIDTH) < total }
}
