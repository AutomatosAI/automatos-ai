'use client'

/**
 * PRD-300 §5.2 (US-210) + PRD-308 D5 — a `Table`'s content: default tabular view or
 * compact monospace log-row presentation (`presentation="log"`) with severity pills.
 * Every cell is plain text: no link, no arbitrary markup.
 */
import type { TablePresentation } from '@/lib/a2ui/limits'
import type { FeedData } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { cellText, isFigureColumn, momentKeys, rowsToShow, tableFooter, type TableColumn } from './table-data'

export interface TableViewProps {
  readonly columns: readonly TableColumn[]
  readonly rows: unknown
  readonly limit?: number
  readonly data: FeedData | null | undefined
  readonly presentation?: TablePresentation
  readonly showsFigures: boolean
}

/** A log keeps its lines' own times: their seconds are what a log is read for. */
const LOG_MOMENTS: ReadonlySet<string> = new Set()
const HEAD = 'border-b border-border pb-1.5 pr-2 font-mono text-[10.5px] font-medium uppercase tracking-[0.04em] text-muted-foreground'

function logLevelClass(raw: string): string {
  const norm = raw.trim().toLowerCase()
  if (norm === 'error' || norm === 'fatal' || norm === 'critical' || norm === 'err') {
    return 'bg-destructive/15 text-destructive'
  }
  if (norm === 'warn' || norm === 'warning') {
    return 'bg-warning/15 text-warning-ink'
  }
  if (norm === 'debug' || norm === 'trace') {
    return 'bg-muted text-muted-foreground'
  }
  return 'bg-success/15 text-success'
}

export function TableView({ columns, rows, limit, data, presentation = 'default', showsFigures }: TableViewProps) {
  if (!showsFigures) return null
  const shown = rowsToShow(rows, limit)
  const isLog = presentation === 'log'
  const moments = isLog ? LOG_MOMENTS : momentKeys(columns, shown)

  return (
    <>
      <div className="min-w-0 overflow-x-auto" data-presentation={presentation}>
        <table className={cn('w-full border-separate border-spacing-0', isLog ? 'font-mono text-[11.5px] leading-snug' : 'text-[13px]')}>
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
                {columns.map((column) => {
                  const text = cellText(row, column, moments)
                  const isLevelCell = isLog && (column.key === 'level' || column.key === 'severity')
                  return (
                    <td
                      key={column.key}
                      className={cn(
                        isLog ? 'py-1 pr-2 align-top' : 'py-[7px] pr-2 align-top',
                        index < shown.length - 1 && 'border-b border-border',
                        isFigureColumn(column) && 'text-right font-mono tabular-nums',
                        isLog && column.key === 'timestamp' && 'whitespace-nowrap text-muted-foreground',
                      )}
                    >
                      {isLevelCell && text ? (
                        <span className={cn('inline-block rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase', logLevelClass(text))}>
                          {text}
                        </span>
                      ) : (
                        text
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="font-mono text-[10.5px] text-muted-foreground">{tableFooter(shown.length, data)}</p>
    </>
  )
}
