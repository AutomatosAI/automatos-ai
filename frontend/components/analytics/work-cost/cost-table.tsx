/** One look for the two tables of "What the work cost": a heading row, then rows whose numbers line up. */
import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'

export interface CostColumn {
  readonly label: string
  /** The first column holds names; the rest are figures, set to the right. */
  readonly figure?: boolean
  /** Left out on a narrow screen. */
  readonly wideOnly?: boolean
}

const cellLook = ({ figure, wideOnly }: CostColumn) =>
  cn('px-4 py-3', figure ? 'text-right tabular-nums' : 'text-left', wideOnly && 'hidden md:table-cell')

interface CostTableProps {
  readonly caption: string
  readonly columns: readonly CostColumn[]
  readonly rows: ReadonlyArray<{ readonly id: string | number; readonly cells: readonly ReactNode[] }>
}

export function CostTable({ caption, columns, rows }: CostTableProps) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <caption className="px-4 pb-2 text-left text-sm font-medium text-foreground">{caption}</caption>
        <thead>
          <tr className="border-b border-border/50 text-xs text-muted-foreground">
            {columns.map((column) => (
              <th key={column.label} scope="col" className={cn(cellLook(column), 'font-medium')}>{column.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id} className="border-b border-border/20 last:border-0">
              {row.cells.map((cell, index) => (
                <td key={columns[index].label} className={cellLook(columns[index])}>{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
