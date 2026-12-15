'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — `radar`: one to three series over three to twelve categories (the first
 * twelve; fewer than three says why in the box: ./chart-unfit.ts), on one scale. The grid is the bars' grid (a dashed
 * hairline in `border`), each series a 2 px line in its colour, dashed in turn as lines are, over the area's wash.
 * Category names in the small mono `muted-foreground`, cut to ten characters on a narrow tile (whole in the readout
 * and the table). Hover shows the readout; the keyboard moves it with the arrow keys. Drawn as wide as the tile and
 * no taller than the chart height.
 */
import { PolarAngleAxis, PolarGrid, Radar, RadarChart, Tooltip } from 'recharts'

import type { ValueFormat } from '@/lib/dashboards/format'

import { seriesColour } from './chart-colours'
import { rowsOf, seriesKey, type ChartSeries } from './chart-data'
import { AREA_FILL, BORDER, CHART_HEIGHT, GRID_DASH, LINE_WIDTH, NARROW_UNDER, SERIES_DASHES, TICK } from './chart-marks'
import { ChartTip } from './chart-tip'
import { RADAR_MOST } from './chart-unfit'

/** On a narrow tile a category name is cut to this many characters. */
const NARROW_NAME = 10
/** Room round the shape for the category names. */
const NAME_ROOM = 28

function cutName(narrow: boolean) {
  return (value: unknown) => {
    const name = String(value)
    return narrow && name.length > NARROW_NAME ? `${name.slice(0, NARROW_NAME - 1)}…` : name
  }
}

export function RadarView({ series, width, format }: { series: readonly ChartSeries[]; width: number; format?: ValueFormat }) {
  const rows = rowsOf(series).slice(0, RADAR_MOST)
  const size = Math.min(width, CHART_HEIGHT)
  return (
    <RadarChart width={width} height={size} data={[...rows]} outerRadius={Math.max(size / 2 - NAME_ROOM, 0)} accessibilityLayer>
      <PolarGrid stroke={BORDER} strokeDasharray={GRID_DASH} />
      <PolarAngleAxis dataKey="x" tick={TICK} axisLine={{ stroke: BORDER }} tickFormatter={cutName(width < NARROW_UNDER)} />
      <Tooltip content={<ChartTip format={format} />} isAnimationActive={false} />
      {series.map((one, index) => {
        const colour = seriesColour(one, index)
        return (
          <Radar
            key={seriesKey(index)}
            dataKey={seriesKey(index)}
            name={one.label}
            stroke={colour}
            strokeWidth={LINE_WIDTH}
            strokeDasharray={SERIES_DASHES[index]}
            fill={colour}
            fillOpacity={AREA_FILL}
            isAnimationActive={false}
          />
        )
      })}
    </RadarChart>
  )
}
