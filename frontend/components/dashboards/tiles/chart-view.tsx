'use client'

/**
 * PRD-300 §5.2 (US-210) — a `Chart`'s content. Every chart has a text alternative: one `role="img"` whose label
 * names the tile, its span and its kind (and for parts, each part and its share). Two or more series are named in a
 * legend, each with its colour and its dash, so a line is told apart without colour. A chart with no figures (its
 * tile shows its state's line alone) draws an empty box with the same alternative. A bar chart of one series may
 * colour each bar (`colourEachBar`); its bars are still named by their x, never by colour alone.
 */
import { useRef } from 'react'

import type { ChartKind } from '@/lib/a2ui/limits'
import type { ValueFormat } from '@/lib/dashboards/format'
import { showing } from '@/lib/dashboards/labels'
import type { FeedThresholds } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { CHART_HEIGHT, CartesianChart } from './chart-cartesian'
import { chartAltOf, hasPoints, partsInAll, partsOf, seriesOf, type ChartSeries } from './chart-data'
import { PartsChart } from './chart-parts'
import { useElementWidth } from './use-element-width'

export interface ChartViewProps {
  readonly label: string
  readonly kind: ChartKind
  readonly series: unknown
  readonly format?: ValueFormat
  /** Each bar its own colour (the catalogue's `colourEachBar`): honoured on bars with one series. */
  readonly colourEachBar?: boolean
  readonly thresholds?: FeedThresholds | null
  readonly showsFigures: boolean
}

const SWATCH_COLOURS: readonly string[] = ['border-chart-1', 'border-chart-2', 'border-chart-3', 'border-chart-4', 'border-chart-5']
const BOX_COLOURS: readonly string[] = ['bg-chart-1', 'bg-chart-2', 'bg-chart-3', 'bg-chart-4', 'bg-chart-5']
/** The legend's dash for each series, as the lines draw them (dash-dot and long dash show as dashed). */
const SWATCH_DASHES: readonly string[] = ['border-solid', 'border-dashed', 'border-dotted', 'border-dashed', 'border-dashed']

function Legend({ kind, series }: { kind: ChartKind; series: readonly ChartSeries[] }) {
  if (series.length < 2) return null
  return (
    <ul className="flex flex-wrap gap-x-3.5 gap-y-1 text-xs">
      {series.map((one, index) => (
        <li key={index} className="inline-flex items-center gap-1.5">
          {kind === 'bar' ? (
            <span aria-hidden className={cn('inline-block h-2.5 w-2.5 rounded-sm', BOX_COLOURS[index])} />
          ) : (
            <span aria-hidden className={cn('inline-block h-0 w-[18px] border-t-2', SWATCH_COLOURS[index], SWATCH_DASHES[index])} />
          )}
          {one.label}
        </li>
      ))}
    </ul>
  )
}

interface MarksProps {
  readonly kind: ChartKind
  readonly series: readonly ChartSeries[]
  readonly format?: ValueFormat
  readonly width: number | null
  readonly colourEachBar?: boolean
  readonly thresholds?: FeedThresholds | null
}

function Marks({ kind, series, format, width, colourEachBar, thresholds }: MarksProps) {
  if (!hasPoints(series)) return null
  if (kind === 'parts') return <PartsChart parts={partsOf(series, format)} />
  if (width === null) return null
  return (
    <CartesianChart
      kind={kind}
      series={series}
      format={format}
      width={width}
      colourEachBar={colourEachBar}
      thresholds={thresholds}
    />
  )
}

export function ChartView({ label, kind, series, format, colourEachBar, thresholds, showsFigures }: ChartViewProps) {
  const box = useRef<HTMLDivElement>(null)
  const width = useElementWidth(box)
  const read = showsFigures ? seriesOf(series) : []
  const inAll = kind === 'parts' ? partsInAll(read) : 0
  const drawn = kind === 'parts' ? partsOf(read, format).length : 0
  return (
    <>
      {kind !== 'parts' && <Legend kind={kind} series={read} />}
      <div
        ref={box}
        role="img"
        aria-label={chartAltOf(label, kind, read, format)}
        className={cn('flex min-w-0 flex-col gap-1.5', kind !== 'parts' && 'w-full')}
        style={kind === 'parts' ? undefined : { minHeight: CHART_HEIGHT }}
      >
        <Marks kind={kind} series={read} format={format} width={width} colourEachBar={colourEachBar} thresholds={thresholds} />
      </div>
      {inAll > drawn && <p className="font-mono text-[10.5px] text-muted-foreground">{showing(drawn, inAll)}</p>}
    </>
  )
}
