'use client'

/**
 * PRD-300 §5.2 (US-210) — a `Stat`'s content: the figure in mono 32, then the change line (an arrow, "up" or "down"
 * in words, the size in mono, the change's label). The line takes `success` or `destructive` only by the `good`
 * direction, the text colour when there is none, and a screen reader hears "better" or "worse". No change given
 * draws no line. No value draws a dash, which a screen reader hears as "No figure".
 *
 * More chart kinds (14 Dec 2026): a `trend` (literal points, or bound to the tile's own feed's `/data/trend`) draws the
 * figure's recent course under it as a small line (./stat-sparkline.tsx); without one, nothing more is drawn.
 */
import { ArrowDown, ArrowUp } from 'lucide-react'

import type { GoodDirection } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { NO_FIGURE, NO_VALUE } from '@/lib/dashboards/labels'
import { cn } from '@/lib/utils'

import { statChangeOf, type ChangeTone, type StatChange } from './stat-change'
import { StatSparkline } from './stat-sparkline'

export interface StatViewProps {
  readonly value: unknown
  readonly change?: unknown
  readonly changeLabel?: string
  readonly good?: GoodDirection
  readonly format?: ValueFormat
  /** The figure's recent course: points, drawn as a small line under it. */
  readonly trend?: unknown
  /** False while the tile shows its state's line alone: the figure is a dash. */
  readonly showsFigures: boolean
}

const TONES: Readonly<Record<ChangeTone, string>> = {
  good: 'text-success',
  bad: 'text-destructive',
  plain: 'text-foreground',
}

function ChangeLine({ change, changeLabel }: { change: StatChange; changeLabel?: string }) {
  const Arrow = change.direction === 'down' ? ArrowDown : ArrowUp
  return (
    <div className={cn('flex flex-wrap items-center gap-1 text-[12.5px]', TONES[change.tone])}>
      {change.direction && <Arrow aria-hidden className="h-[13px] w-[13px]" strokeWidth={2} />}
      {change.words && <span>{change.words}</span>}
      <span className="font-mono font-medium tabular-nums">{change.size}</span>
      {change.judgement && <span className="sr-only">{`, ${change.judgement}`}</span>}
      {changeLabel && <span className="text-muted-foreground">{changeLabel}</span>}
    </div>
  )
}

/** A figure in mono 32, or a dash a screen reader hears as "No figure" when `text` is empty (a `Progress` draws its own the same way). */
export function Figure({ text }: { text: string }) {
  if (text === '') {
    return (
      <div className="font-mono text-[32px] font-medium leading-[1.05] tracking-[-0.02em] text-muted-foreground">
        <span aria-hidden>{NO_VALUE}</span>
        <span className="sr-only">{NO_FIGURE}</span>
      </div>
    )
  }
  return <div className="font-mono text-[32px] font-medium leading-[1.05] tracking-[-0.02em] tabular-nums">{text}</div>
}

export function StatView({ value, change, changeLabel, good, format, trend, showsFigures }: StatViewProps) {
  const text = showsFigures ? formatValue(value, format) : ''
  const line = showsFigures ? statChangeOf(change, good, format) : null
  return (
    <>
      <Figure text={text} />
      {line && <ChangeLine change={line} changeLabel={changeLabel} />}
      {showsFigures && trend !== undefined && <StatSparkline trend={trend} format={format} />}
    </>
  )
}
