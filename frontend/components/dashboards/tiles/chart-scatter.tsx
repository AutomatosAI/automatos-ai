'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — `scatter`: one to three series of pairs of numbers (a pairs shape gives
 * each row as a point: `x`, `y` and a `label`), on two number axes in the bars' look. Each point is a dot 8 px across
 * in its series' colour with a 2 px ring in the card's colour, so dots that overlap stay apart, and a pointer finds it
 * by a target 24 px across. The readout names the point and gives both numbers. Points whose x is not a number are
 * left out; with none, the box says why (./chart-unfit.ts). The chart's footer says when the feed held more points
 * than it gave ("Showing 500 of 1,240").
 */
import { CartesianGrid, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'

import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { FIGURE_HEADS } from '@/lib/dashboards/labels-chart-view'

import { SURFACE_COLOUR, seriesColour } from './chart-colours'
import type { ChartSeries } from './chart-data'
import { BORDER, CHART_HEIGHT, CROSSHAIR, DOT_RADIUS, GRID_DASH, GRID_LINES, HIT_RADIUS, MARGIN, SURFACE_GAP, TICK, Y_AXIS_WIDTH } from './chart-marks'
import { TipView } from './chart-tip'

interface PlottedPoint {
  readonly x: number
  readonly y: number
  readonly label: string
  readonly fill: string
}

const ACROSS_FORMAT: ValueFormat = { style: 'number' }

/** A series' points that are pairs of numbers, with its colour. */
export function plottedOf(one: ChartSeries, index: number): readonly PlottedPoint[] {
  const fill = seriesColour(one, index)
  return one.points.flatMap((point) =>
    typeof point.x === 'number' ? [{ x: point.x, y: point.y, label: point.label === undefined ? '' : String(point.label), fill }] : [],
  )
}

interface DotProps {
  readonly cx?: number
  readonly cy?: number
  readonly fill?: string
}

/** A dot with its ring, over a larger target the pointer finds it by. */
function Dot({ cx = 0, cy = 0, fill }: DotProps) {
  return (
    <g>
      <circle cx={cx} cy={cy} r={HIT_RADIUS} fill="transparent" />
      <circle cx={cx} cy={cy} r={DOT_RADIUS} fill={fill} stroke={SURFACE_COLOUR} strokeWidth={SURFACE_GAP} />
    </g>
  )
}

interface ScatterTipProps {
  readonly active?: boolean
  readonly payload?: readonly { readonly payload?: unknown }[]
  readonly format?: ValueFormat
}

function ScatterTip({ active, payload, format }: ScatterTipProps) {
  const point = payload?.[0]?.payload as PlottedPoint | undefined
  if (active !== true || point === undefined) return null
  const lines = [
    { colour: point.fill, name: FIGURE_HEADS.across, value: formatValue(point.x, ACROSS_FORMAT) },
    { colour: point.fill, name: FIGURE_HEADS.up, value: formatValue(point.y, format) },
  ]
  return <TipView content={{ title: point.label, lines }} />
}

export function ScatterView({ series, width, format }: { series: readonly ChartSeries[]; width: number; format?: ValueFormat }) {
  const axisFormat: ValueFormat = { style: 'number', ...format, compact: true }
  return (
    <ScatterChart width={width} height={CHART_HEIGHT} margin={MARGIN} accessibilityLayer>
      <CartesianGrid stroke={BORDER} strokeDasharray={GRID_DASH} />
      <XAxis type="number" dataKey="x" tick={TICK} tickLine={false} axisLine={{ stroke: BORDER }} tickCount={GRID_LINES + 1} />
      <YAxis
        type="number"
        dataKey="y"
        tick={TICK}
        tickLine={false}
        axisLine={false}
        tickCount={GRID_LINES + 1}
        width={Y_AXIS_WIDTH}
        tickFormatter={(value: number) => formatValue(value, axisFormat)}
      />
      <Tooltip content={<ScatterTip format={format} />} cursor={CROSSHAIR} isAnimationActive={false} />
      {series.map((one, index) => (
        <Scatter key={index} name={one.label} data={[...plottedOf(one, index)]} fill={seriesColour(one, index)} shape={<Dot />} isAnimationActive={false} />
      ))}
    </ScatterChart>
  )
}
