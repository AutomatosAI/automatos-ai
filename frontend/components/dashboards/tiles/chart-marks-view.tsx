'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — which renderer draws each of the fifteen kinds. The kinds drawn in plain
 * markup (parts, funnel, heatmap, and the list beside a pie or a donut) draw before the tile is measured; the chart
 * library's kinds need the tile's measured width and draw nothing until then (and in jsdom, which has no
 * `ResizeObserver`).
 */
import type { ReactNode } from 'react'

import type { ChartKind } from '@/lib/a2ui/limits'
import type { ValueFormat } from '@/lib/dashboards/format'
import type { FeedThresholds } from '@/lib/dashboards/types'

import { CartesianChart, type CartesianKind } from './chart-cartesian'
import { hasPoints, type ChartSeries } from './chart-data'
import { TREEMAP_MOST, drawnSeries, funnelStages, gridOf, partsOf } from './chart-folds'
import { FunnelChart } from './chart-funnel'
import { HeatmapChart } from './chart-heatmap'
import { PartsChart } from './chart-parts'
import { RadarView } from './chart-radar'
import { RoundChart } from './chart-round'
import { ScatterView } from './chart-scatter'
import { TreemapChart } from './chart-treemap'

export interface MarksProps {
  readonly kind: ChartKind
  readonly series: readonly ChartSeries[]
  readonly format?: ValueFormat
  readonly width: number | null
  readonly colourEachBar?: boolean
  readonly thresholds?: FeedThresholds | null
}

type Measured = Omit<MarksProps, 'width'> & { readonly width: number }
type Draw = (props: MarksProps) => ReactNode

/** A renderer that needs the tile's width: nothing until it is measured. */
function measured(draw: (props: Measured) => ReactNode): Draw {
  return (props) => (props.width === null ? null : draw({ ...props, width: props.width }))
}

const cartesian: Draw = measured(({ kind, series, format, width, colourEachBar, thresholds }) => (
  <CartesianChart kind={kind as CartesianKind} series={drawnSeries(kind, series)} format={format} width={width} colourEachBar={colourEachBar}
    thresholds={thresholds} />
))

const round: Draw = ({ kind, series, format, width }) => (
  <RoundChart kind={kind === 'donut' ? 'donut' : 'pie'} parts={partsOf(series, format)} width={width} format={format} />
)

const heatmap: Draw = ({ series, format, width }) => {
  const grid = gridOf(series)
  return grid === null ? null : <HeatmapChart grid={grid} width={width} format={format} />
}

/** Each kind's renderer; a `Record`, so a kind added to the catalogue without one does not compile. */
const DRAW: Readonly<Record<ChartKind, Draw>> = {
  bar: cartesian,
  line: cartesian,
  area: cartesian,
  parts: ({ series, format }) => <PartsChart parts={partsOf(series, format)} />,
  'bar-horizontal': cartesian,
  'bar-stacked': cartesian,
  'bar-line': cartesian,
  'area-stacked': cartesian,
  pie: round,
  donut: round,
  treemap: measured(({ series, format, width }) => <TreemapChart parts={partsOf(series, format, TREEMAP_MOST)} width={width} format={format} />),
  funnel: ({ series, format }) => <FunnelChart stages={funnelStages(series, format).stages} />,
  radar: measured(({ series, format, width }) => <RadarView series={series} width={width} format={format} />),
  scatter: measured(({ series, format, width }) => <ScatterView series={series} width={width} format={format} />),
  heatmap,
}

/** The marks of a chart of `kind`; nothing without a point. */
export function ChartMarks(props: MarksProps) {
  if (!hasPoints(props.series)) return null
  return <>{DRAW[props.kind](props)}</>
}
