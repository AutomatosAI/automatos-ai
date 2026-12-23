/** What the blocks of LLM & Costs draw with: the colours of the models, who pays, and one look for their tables. */
import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { DASH, formatMoney } from '@/lib/analytics-figures'
import { billingBadge } from '@/lib/analytics-usage'
import { cn } from '@/lib/utils'

/** The rows a table shows before Show more. */
export const COST_ROWS_SHOWN = 10

/** Distinct colours for the lines of the chart, the same for a model wherever its place is the same. */
const MODEL_COLOURS = [
  '#60B5FF', // sky blue
  '#72BF78', // green
  '#ff6b35', // orange
  '#a78bfa', // purple
  '#f472b6', // pink
  '#fbbf24', // amber
  '#34d399', // emerald
  '#f87171', // red
  '#38bdf8', // cyan
  '#c084fc', // violet
]

export function colourAt(index: number): string {
  return MODEL_COLOURS[index % MODEL_COLOURS.length]
}

/** The same colour for the same name, whatever its place in the list. */
export function colourOf(name: string): string {
  const hash = Array.from(name).reduce((sum, letter) => (sum * 31 + (letter.codePointAt(0) ?? 0)) | 0, 0)
  return colourAt(Math.abs(hash))
}

const BILLING_TONE: Record<string, string> = {
  paid: 'border-[hsl(var(--warning))]/40 text-[hsl(var(--warning))]',
  free: 'border-[hsl(var(--success))]/40 text-[hsl(var(--success))]',
  subscription: 'border-[hsl(var(--agent))]/40 text-[hsl(var(--agent))]',
  unknown: 'border-border/40 text-muted-foreground',
}

export function BillingBadge({ billing }: { readonly billing?: string | null }) {
  const badge = billingBadge(billing)
  return (
    <Badge variant="outline" className={cn('whitespace-nowrap px-1.5 py-0 text-[10px]', BILLING_TONE[badge.tone])}>
      {badge.label}
    </Badge>
  )
}

/** Dollars when metered, the honest word when the plan or a free tier paid. */
export function costText(cost: number, tokens: number, billing?: string | null): string {
  if (cost > 0) return formatMoney(cost)
  if (tokens > 0 && billing === 'subscription') return 'plan'
  if (tokens > 0 && billing === 'free') return 'free'
  return formatMoney(0)
}

const MS_PER_SECOND = 1000

/** "840ms", "2.4s"; a dash where no call was timed. */
export function latencyText(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return DASH
  return ms >= MS_PER_SECOND ? `${(ms / MS_PER_SECOND).toFixed(1)}s` : `${Math.round(ms)}ms`
}

export function FailedCalls({ count }: { readonly count: number }) {
  if (count === 0) return null
  return <span className="ml-1.5 whitespace-nowrap text-[10px] text-[hsl(var(--destructive))]">{count.toLocaleString()} failed</span>
}

export interface SpendColumn {
  readonly label: string
  /** Tells two columns with one label apart. */
  readonly id?: string
  readonly right?: boolean
  /** The narrowest screen the column is drawn on; every screen when left out. */
  readonly from?: 'md' | 'lg'
}

const FROM = { md: 'hidden md:table-cell', lg: 'hidden lg:table-cell' } as const

function columnClass({ right, from }: Pick<SpendColumn, 'right' | 'from'>): string {
  return cn(right ? 'text-right' : 'text-left', from && FROM[from])
}

interface SpendTableProps {
  readonly label: string
  readonly columns: readonly SpendColumn[]
  /** The rows. */
  readonly children: ReactNode
}

/** A table as long as its rows, with no scroll box down. On a phone it scrolls across inside itself, never the page. */
export function SpendTable({ label, columns, children }: SpendTableProps) {
  return (
    <div className="min-w-0 overflow-x-auto">
      <table className="w-full" aria-label={label}>
        <thead>
          <tr className="border-b border-border/50">
            {columns.map((column) => (
              <th
                key={column.id ?? column.label}
                scope="col"
                className={cn('px-3 py-2 text-[11px] font-medium uppercase tracking-wider text-muted-foreground', columnClass(column))}
              >
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  )
}

export function SpendRow({ children }: { readonly children: ReactNode }) {
  return <tr className="border-b border-border/20 transition-colors last:border-b-0 hover:bg-secondary/10">{children}</tr>
}

interface SpendCellProps extends Pick<SpendColumn, 'right' | 'from'> {
  readonly children: ReactNode
  readonly className?: string
}

export function SpendCell({ right, from, className, children }: SpendCellProps) {
  return <td className={cn('px-3 py-2.5 text-sm', right && 'tabular-nums', columnClass({ right, from }), className)}>{children}</td>
}

/** A second line in a cell. */
export function CellNote({ children }: { readonly children: ReactNode }) {
  return <span className="block text-[10px] text-muted-foreground">{children}</span>
}

/** How much of the largest row, or of the whole, this one is. */
export function ShareBar({ share, colour, className }: { readonly share: number; readonly colour: string; readonly className?: string }) {
  return (
    <div className={cn('overflow-hidden rounded-full bg-secondary/30', className)} aria-hidden="true">
      <div className="h-full rounded-full" style={{ width: `${Math.min(100, Math.max(0, share * 100))}%`, background: colour }} />
    </div>
  )
}
