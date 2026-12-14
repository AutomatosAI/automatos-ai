'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — `heatmap`: a grid shape's cells, its columns along the top (x: days, hours,
 * categories) and its rows down the side (group), each cell coloured by its step of five equal steps between the least
 * and the most, on ONE hue: `chart-1` at stepped alpha over the card (./chart-colours.ts `rampStep`), never a rainbow
 * and never a hex. The cells stand apart by the 2 px surface gap and carry no text; the scale under the grid names
 * the edges of the steps, each name as wide as it needs; the pointer over a cell shows its row, column and value.
 *
 * Width (./chart-heatmap-fit.ts): date columns keep the newest that fit (the chart's footer says how many); any other
 * columns (weekdays, hours) are all kept, narrowing to a floor, and past it the grid scrolls sideways inside the tile,
 * a keyboard reaching it by Tab. A cell is never shorter than 12 px or taller than 24. Unmeasured, every column is
 * drawn. Plain markup.
 */
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { HEATMAP_SCROLLS, cellTitle } from '@/lib/dashboards/labels-chart-view'

import { rampStep } from './chart-colours'
import type { PointKey } from './chart-data'
import { cellKey, type HeatGrid } from './chart-folds'
import { columnFit, rowLabelWidth, type ColumnFit } from './chart-heatmap-fit'
import { BAR_RADIUS, CHART_HEIGHT, SURFACE_GAP } from './chart-marks'
import { MarkTip, useMarkTip } from './chart-tip'

const CELL_MIN_HEIGHT = 12
const CELL_MAX_HEIGHT = 24
/** Room the column names and the scale take from the chart's height. */
const FRAME_ROOM = 48
/** A column name needs about this much room; names in between are left out. */
const COLUMN_NAME_PX = 40

function cellHeight(rows: number): number {
  const fit = Math.floor((CHART_HEIGHT - FRAME_ROOM) / Math.max(rows, 1)) - SURFACE_GAP
  return Math.min(Math.max(fit, CELL_MIN_HEIGHT), CELL_MAX_HEIGHT)
}

/** Every how many columns a name is written: as many as fit their room at the width a cell is drawn. */
function nameEvery(fit: ColumnFit, width: number | null): number {
  if (width === null) return 1
  const spread = (width - rowLabelWidth(width) + SURFACE_GAP) / Math.max(fit.shown, 1) - SURFACE_GAP
  const cell = fit.scrolls ? fit.cell : Math.max(spread, fit.cell)
  return Math.max(Math.ceil(COLUMN_NAME_PX / (cell + SURFACE_GAP)), 1)
}

function Scale({ grid, format }: { grid: HeatGrid; format?: ValueFormat }) {
  return (
    <div aria-hidden className="flex flex-wrap items-start gap-x-2 gap-y-1 pt-1.5 font-mono text-[10.5px] text-muted-foreground">
      {grid.edges.slice(0, -1).map((edge, step) => (
        <div key={step} className="flex min-w-[24px] flex-col gap-0.5">
          <span className="block h-2" style={{ background: rampStep(step), borderRadius: BAR_RADIUS }} />
          <span className="whitespace-nowrap">{formatValue(edge, format)}</span>
        </div>
      ))}
      <span className="self-end whitespace-nowrap">{formatValue(grid.most, format)}</span>
    </div>
  )
}

interface CellsProps {
  readonly grid: HeatGrid
  readonly columns: readonly PointKey[]
  readonly fit: ColumnFit
  readonly every: number
  readonly width: number | null
  readonly format?: ValueFormat
  readonly marks: ReturnType<typeof useMarkTip>['marks']
}

function Cells({ grid, columns, fit, every, width, format, marks }: CellsProps) {
  const height = cellHeight(grid.rows.length)
  const label = rowLabelWidth(width)
  const template = `${label}px repeat(${columns.length}, minmax(${fit.cell}px, 1fr))`
  const least = fit.scrolls ? label + columns.length * (fit.cell + SURFACE_GAP) : undefined
  return (
    <div aria-hidden className="grid text-[10.5px]" style={{ gridTemplateColumns: template, gap: SURFACE_GAP, minWidth: least }}>
      <span />
      {columns.map((column, at) => (
        <span key={`c${at}`} className="overflow-visible whitespace-nowrap font-mono text-muted-foreground">
          {at % every === 0 ? String(column) : ''}
        </span>
      ))}
      {grid.rows.map((row) => [
        <span key={`r${String(row)}`} className="truncate pr-1.5 text-muted-foreground" style={{ height, lineHeight: `${height}px` }} title={String(row)}>
          {String(row)}
        </span>,
        ...columns.map((column) => {
          const cell = grid.cells.get(cellKey(row, column))
          const tip = { title: cellTitle(String(row), String(column)), lines: [{ colour: rampStep(cell?.step ?? 0), name: String(row), value: formatValue(cell?.value, format) }] }
          return (
            <span
              key={cellKey(row, column)}
              className="block"
              style={{ height, borderRadius: BAR_RADIUS, background: cell === undefined ? 'transparent' : rampStep(cell.step) }}
              {...(cell === undefined ? {} : marks(tip))}
            />
          )
        }),
      ])}
    </div>
  )
}

export function HeatmapChart({ grid, width, format }: { grid: HeatGrid; width: number | null; format?: ValueFormat }) {
  const { placed, marks } = useMarkTip()
  const fit = columnFit(grid.columns, width)
  const columns = grid.columns.slice(grid.columns.length - fit.shown)
  const cells = <Cells grid={grid} columns={columns} fit={fit} every={nameEvery(fit, width)} width={width} format={format} marks={marks} />
  return (
    <>
      {fit.scrolls ? (
        <div tabIndex={0} role="group" aria-label={HEATMAP_SCROLLS} data-heatmap-scrolls className="min-w-0 overflow-x-auto focus-visible:outline focus-visible:outline-2 focus-visible:outline-ring">
          {cells}
        </div>
      ) : (
        cells
      )}
      <Scale grid={grid} format={format} />
      <MarkTip placed={placed} />
    </>
  )
}
