'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — the screen reader's table of a chart: every value of every kind, outside
 * the chart's picture (`role="img"`), hidden from sight. It is named by the tile's label (a name, not a caption, so the
 * label's words are not written twice on the page); its rows and columns are the
 * chart's figures (./chart-figures.ts). At most a hundred rows, then "and N more". "Show the figures" in the tile's
 * menu shows the same figures to everyone (./chart-view.tsx).
 */
import { andMore } from '@/lib/dashboards/labels-chart-view'

import type { ChartFigures } from './chart-figures'
import { cellText, momentKeys } from './table-data'

/** The most rows the screen reader's table reads. */
export const SCREEN_TABLE_MOST = 100

export function ChartScreenTable({ label, figures }: { label: string; figures: ChartFigures }) {
  const rows = figures.rows.slice(0, SCREEN_TABLE_MOST)
  const more = figures.rows.length - rows.length
  const moments = momentKeys(figures.columns, rows)
  return (
    <table className="sr-only" aria-label={label} data-chart-table>
      <thead>
        <tr>
          {figures.columns.map((column) => (
            <th key={column.key} scope="col">
              {column.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row, index) => (
          <tr key={index}>
            {figures.columns.map((column) => (
              <td key={column.key}>{cellText(row, column, moments)}</td>
            ))}
          </tr>
        ))}
        {more > 0 && (
          <tr>
            <td colSpan={figures.columns.length}>{andMore(more)}</td>
          </tr>
        )}
      </tbody>
    </table>
  )
}
