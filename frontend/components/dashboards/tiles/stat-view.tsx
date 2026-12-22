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
import { formatFor, formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { NO_FIGURE, NO_VALUE } from '@/lib/dashboards/labels'
import type { AlertOp, AlertSeverity, AlertStatus, FeedThresholds } from '@/lib/dashboards/types'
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
  readonly thresholds?: FeedThresholds | null
  readonly alertStatus?: AlertStatus | null
  readonly alertOp?: AlertOp | null
  readonly alertSeverity?: AlertSeverity | null
  /** False while the tile shows its state's line alone: the figure is a dash. */
  readonly showsFigures: boolean
}

type ThresholdLevel = 'ok' | 'warn' | 'critical'

const THRESHOLD_STYLES: Readonly<Record<ThresholdLevel, { label: string; className: string }>> = {
  ok: { label: 'OK', className: 'border-border text-success' },
  warn: { label: 'Warning', className: 'border-warning-ink/40 text-warning-ink' },
  critical: { label: 'Critical', className: 'border-destructive/40 text-destructive' },
}

export function thresholdLevelOf(
  value: unknown,
  thresholds?: FeedThresholds | null,
  alertStatus?: AlertStatus | null,
  alertOp?: AlertOp | null,
  alertSeverity?: AlertSeverity | null,
): ThresholdLevel | null {
  if (alertStatus === 'firing') return alertSeverity === 'warn' ? 'warn' : 'critical'
  if (alertStatus === 'pending') return 'warn'
  if (!thresholds) return alertStatus === 'ok' || alertStatus === 'resolved' ? 'ok' : null
  const num = typeof value === 'number' && Number.isFinite(value) ? value : null
  if (num === null) return null
  const lowerIsWorse =
    alertOp === 'lt'
    || alertOp === 'lte'
    || (thresholds.warn !== undefined && thresholds.critical !== undefined && thresholds.warn > thresholds.critical)
  if (lowerIsWorse) {
    if (thresholds.critical !== undefined && num <= thresholds.critical) return 'critical'
    if (thresholds.warn !== undefined && num <= thresholds.warn) return 'warn'
    return 'ok'
  }
  if (thresholds.critical !== undefined && num >= thresholds.critical) return 'critical'
  if (thresholds.warn !== undefined && num >= thresholds.warn) return 'warn'
  return 'ok'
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

export function StatView({
  value, change, changeLabel, good, format, trend, thresholds, alertStatus, alertOp, alertSeverity, showsFigures,
}: StatViewProps) {
  const text = showsFigures ? formatValue(value, formatFor(value, format)) : ''
  const line = showsFigures ? statChangeOf(change, good, format) : null
  const level = showsFigures ? thresholdLevelOf(value, thresholds, alertStatus, alertOp, alertSeverity) : null
  return (
    <>
      <div className="flex items-baseline gap-2.5">
        <Figure text={text} />
        {level !== null && (
          <span
            data-threshold-level={level}
            className={cn(
              'inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[10.5px] font-medium uppercase tracking-wide',
              THRESHOLD_STYLES[level].className,
            )}
          >
            {THRESHOLD_STYLES[level].label}
          </span>
        )}
      </div>
      {line && <ChangeLine change={line} changeLabel={changeLabel} />}
      {showsFigures && trend !== undefined && <StatSparkline trend={trend} format={format} />}
    </>
  )
}
