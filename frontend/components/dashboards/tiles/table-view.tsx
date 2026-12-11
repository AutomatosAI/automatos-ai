'use client'

/**
 * PRD-300 §5.2 (US-210) — a `Table`'s content: a plain table with mono capitals for headers, a rule under each row
 * but the last, figures right-aligned in mono by their column's format, and the footer "Showing n of total" (or
 * "Showing n"). Wider than its tile, it scrolls inside the tile. Every cell is text: no link, no markup.
 */
import type { FeedData } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { cellText, isFigureColumn, rowsToShow, tableFooter, type TableColumn } from './table-data'

export interface TableViewProps {
  readonly columns: readonly TableColumn[]
  readonly rows: unknown
  readonly limit?: number
  readonly data: FeedData | null | undefined
  readonly showsFigures: boolean
}

const HEAD = 'border-b border-border pb-1.5 pr-2 font-mono text-[10.5px] font-medium uppercase tracking-[0.04em] text-muted-foreground'

export function TableView({ columns, rows, limit, data, showsFigures }: TableViewProps) {
  if (!showsFigures) return null
  const shown = rowsToShow(rows, limit)
  return (
    <>
      <div className="min-w-0 overflow-x-auto">
        <table className="w-full border-separate border-spacing-0 text-[13px]">
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column.key} scope="col" className={cn(HEAD, isFigureColumn(column) ? 'text-right' : 'text-left')}>
                  {column.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((row, index) => (
              <tr key={index}>
                {columns.map((column) => (
                  <td
                    key={column.key}
                    className={cn(
                      'py-[7px] pr-2 align-top',
                      index < shown.length - 1 && 'border-b border-border',
                      isFigureColumn(column) && 'text-right font-mono tabular-nums',
                    )}
                  >
                    {cellText(row, column)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="font-mono text-[10.5px] text-muted-foreground">{tableFooter(shown.length, data)}</p>
    </>
  )
}
