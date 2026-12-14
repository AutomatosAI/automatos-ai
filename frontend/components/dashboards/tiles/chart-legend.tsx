'use client'

/**
 * PRD-300 §5.2 (US-210) — a chart's legend: shown for two or more series, none for one (the tile's label says what is
 * plotted). Each series is named in text, beside its mark in its colour, so it is never told by colour alone: a square
 * for bars, a line with its dash for lines and areas (and the last series of bars with a line), a dot for a scatter.
 * The kinds that list their parts (parts, pie, donut, funnel, treemap) and the heatmap's scale are their own legend.
 */
import type { ChartKind } from '@/lib/a2ui/limits'
import { cn } from '@/lib/utils'

import { seriesColour } from './chart-colours'
import type { ChartSeries } from './chart-data'

type Key = 'box' | 'line' | 'dot'

/** The legend's dash for each series, as the lines draw them (dash-dot and long dash show as dashed). */
const SWATCH_DASHES: readonly string[] = ['border-solid', 'border-dashed', 'border-dotted', 'border-dashed', 'border-dashed']
const BAR_KINDS: ReadonlySet<ChartKind> = new Set<ChartKind>(['bar', 'bar-horizontal', 'bar-stacked'])
/** The kinds whose series a legend names. */
export const LEGEND_KINDS: ReadonlySet<ChartKind> = new Set<ChartKind>([
  'bar', 'line', 'area', 'bar-horizontal', 'bar-stacked', 'bar-line', 'area-stacked', 'radar', 'scatter',
])

function keyOf(kind: ChartKind, index: number, count: number): Key {
  if (kind === 'scatter') return 'dot'
  if (BAR_KINDS.has(kind)) return 'box'
  if (kind === 'bar-line') return index === count - 1 ? 'line' : 'box'
  return 'line'
}

function Swatch({ shape, colour, index }: { shape: Key; colour: string; index: number }) {
  if (shape === 'box') return <span aria-hidden className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: colour }} />
  if (shape === 'dot') return <span aria-hidden className="inline-block h-2 w-2 rounded-full" style={{ background: colour }} />
  return <span aria-hidden className={cn('inline-block h-0 w-[18px] border-t-2', SWATCH_DASHES[index])} style={{ borderColor: colour }} />
}

export function ChartLegend({ kind, series }: { kind: ChartKind; series: readonly ChartSeries[] }) {
  if (series.length < 2 || !LEGEND_KINDS.has(kind)) return null
  return (
    <ul className="flex flex-wrap gap-x-3.5 gap-y-1 text-xs" data-chart-legend>
      {series.map((one, index) => (
        <li key={index} className="inline-flex items-center gap-1.5">
          <Swatch shape={keyOf(kind, index, series.length)} colour={seriesColour(one, index)} index={index} />
          {one.label}
        </li>
      ))}
    </ul>
  )
}
