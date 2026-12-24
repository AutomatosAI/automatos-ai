'use client'

/**
 * PRD-300 §5.2 (US-210) — a `Chart`'s content, for each of its fifteen kinds (more chart kinds, 14 Dec 2026).
 *
 * - Every chart has a text alternative: one `role="img"` whose label names the tile and what the chart holds, by its
 *   kind (./chart-alt.ts), and beside it, out of sight, a table of every value for a screen reader (./chart-table.tsx).
 * - Two or more series are named in a legend (./chart-legend.tsx); the wholes list their parts beside the picture.
 * - The height rule: every kind's box keeps the chart height at least, the wholes, the funnel and the heatmap centred
 *   in it. Tiles side by side stretch to one height, so a parts tile used to sit short beside a chart (its bar and
 *   list are about 145 px against the chart's 190) and left an empty band under its list; now every chart tile
 *   reserves the same box, whatever its kind. Bars across past seven categories draw taller.
 * - States: a chart with no figures (its tile shows its state's line alone) draws an empty box with the same
 *   alternative; kept figures (partial, stale, failed) are drawn quieter by the frame; figures that cannot be drawn as
 *   the kind (./chart-unfit.ts) say why in the box.
 * - "Show the figures" in the tile's menu (./tile-figures.tsx) swaps the chart for a table of its figures, drawn by the
 *   Table's own view, and back. The table holds every figure of the chart, past the rows a Table may show, and scrolls
 *   in its own box.
 * - A footer says when a chart draws fewer figures than it holds (./chart-notes.ts). The note that it draws fewer of a
 *   telemetry feed's series than the query answered also stands under the table of figures, which holds the drawn
 *   series only; the other kinds' notes stand under the chart alone. It is said only when `seriesOnOwnFeed` (every
 *   series bound to the tile's own feed, read from the raw component by the Chart's implementation); absent, never.
 * - A bar chart of one series may colour each bar (`colourEachBar`); its bars are still named by their x.
 */
import { useRef } from 'react'

import type { ChartKind } from '@/lib/a2ui/limits'
import type { ValueFormat } from '@/lib/dashboards/format'
import type { FeedData, FeedThresholds } from '@/lib/dashboards/types'

import { chartAltOf } from './chart-alt'
import { hasPoints, seriesOf, type ChartSeries } from './chart-data'
import { figuresOf } from './chart-figures'
import { drawnSeries } from './chart-folds'
import { ChartLegend } from './chart-legend'
import { CHART_HEIGHT } from './chart-marks'
import { ChartMarks } from './chart-marks-view'
import { chartNoteOf, seriesNoteOf } from './chart-notes'
import { ChartScreenTable } from './chart-table'
import { unfitReason } from './chart-unfit'
import { TableView } from './table-view'
import { useTileFigures } from './tile-figures'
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
  /** True when every series is bound to the tile's own feed: only then may the chart say how many of that feed's
   * series it draws (./chart-notes.ts). Absent is false. */
  readonly seriesOnOwnFeed?: boolean
}

const BOX_STYLE = { minHeight: CHART_HEIGHT }
/** The table of figures scrolls past this height: a series may hold hundreds of points. */
const FIGURES_BOX = 'max-h-[320px] min-w-0 overflow-y-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'
const NOTE = 'font-mono text-[10.5px] text-muted-foreground'

interface PictureProps {
  readonly label: string
  readonly kind: ChartKind
  readonly series: readonly ChartSeries[]
  readonly format?: ValueFormat
  readonly colourEachBar?: boolean
  readonly width: number | null
  readonly data: FeedData | null | undefined
  readonly thresholds?: FeedThresholds | null
  readonly seriesOnOwnFeed: boolean
}

/** The chart itself: its legend, its box (or the sentence saying why it cannot be drawn) and its footer. */
function ChartPicture({ label, kind, series, format, colourEachBar, width, data, thresholds, seriesOnOwnFeed }: PictureProps) {
  const unfit = hasPoints(series) ? unfitReason(kind, series) : null
  if (unfit !== null) {
    return (
      <div data-chart-box={kind} className="flex w-full min-w-0 items-center justify-center" style={BOX_STYLE}>
        <p className="max-w-[40ch] text-center text-[12.5px] text-muted-foreground">{unfit}</p>
      </div>
    )
  }
  const note = chartNoteOf(kind, series, width, data, seriesOnOwnFeed)
  return (
    <>
      <ChartLegend kind={kind} series={drawnSeries(kind, series)} />
      <div
        role="img"
        aria-label={chartAltOf(label, kind, series, format)}
        data-chart-box={kind}
        data-mark-tips
        className="relative flex w-full min-w-0 flex-col justify-center gap-1.5"
        style={BOX_STYLE}
      >
        <ChartMarks kind={kind} series={series} format={format} width={width} colourEachBar={colourEachBar} thresholds={thresholds} />
      </div>
      {note !== null && <p className={NOTE}>{note}</p>}
    </>
  )
}

export function ChartView({ label, kind, series, format, colourEachBar, thresholds, showsFigures, seriesOnOwnFeed = false }: ChartViewProps) {
  const box = useRef<HTMLDivElement>(null)
  const width = useElementWidth(box)
  const read = showsFigures ? seriesOf(series) : []
  const drawable = hasPoints(read)
  const { asTable, data } = useTileFigures(drawable)
  const figures = figuresOf(kind, read, format)
  const tableNote = asTable ? seriesNoteOf(read, data, seriesOnOwnFeed) : null
  return (
    <div ref={box} className="flex min-w-0 flex-col gap-1.5">
      {asTable ? (
        <>
          <div role="group" aria-label={label} tabIndex={0} className={FIGURES_BOX}>
            <TableView columns={figures.columns} rows={figures.rows} limit={figures.rows.length} data={{ total: figures.rows.length }} showsFigures />
          </div>
          {tableNote !== null && <p className={NOTE}>{tableNote}</p>}
        </>
      ) : (
        <ChartPicture label={label} kind={kind} series={read} format={format} colourEachBar={colourEachBar} width={width} data={data}
          thresholds={thresholds} seriesOnOwnFeed={seriesOnOwnFeed} />
      )}
      {drawable && !asTable && <ChartScreenTable label={label} figures={figures} />}
    </div>
  )
}
