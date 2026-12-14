'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — `heatmap`: a grid shape's cells, its columns along the top (x: days, hours,
 * categories) and its rows down the side (group), each cell coloured by its step of five equal steps between the least
 * and the most, on ONE hue: `chart-1` at stepped alpha over the card (./chart-colours.ts `rampStep`), never a rainbow
 * and never a hex. The cells stand apart by the 2 px surface gap and carry no text; the scale under the grid names
 * the edges of the steps, and the pointer over a cell shows its row, column and value. A tile too narrow for every
 * column keeps the newest (the chart's footer says how many); a cell is never narrower than 12 px nor shorter than 12
 * or taller than 24. Unmeasured, every column is drawn. Plain markup.
 */
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { cellTitle } from '@/lib/dashboards/labels-chart-view'

import { rampStep } from './chart-colours'
import { cellKey, type HeatGrid } from './chart-folds'
import { BAR_RADIUS, CHART_HEIGHT, NARROW_UNDER, SURFACE_GAP } from './chart-marks'
import { MarkTip, useMarkTip } from './chart-tip'

const CELL_MIN_WIDTH = 12
const CELL_MIN_HEIGHT = 12
const CELL_MAX_HEIGHT = 24
/** The row names' column: wider from medium width up. */
const ROW_LABEL_WIDE = 72
const ROW_LABEL_NARROW = 48
/** Room the column names and the scale take from the chart's height. */
const FRAME_ROOM = 48
/** A column name needs about this much room; names in between are left out. */
const COLUMN_NAME_PX = 40

function rowLabelWidth(width: number | null): number {
  return width !== null && width < NARROW_UNDER ? ROW_LABEL_NARROW : ROW_LABEL_WIDE
}

/** How many of `total` columns a tile `width` wide draws (all when unmeasured). */
export function columnsShown(total: number, width: number | null): number {
  if (width === null) return total
  const room = width - rowLabelWidth(width)
  return Math.max(Math.min(total, Math.floor((room + SURFACE_GAP) / (CELL_MIN_WIDTH + SURFACE_GAP))), 1)
}

function cellHeight(rows: number): number {
  const fit = Math.floor((CHART_HEIGHT - FRAME_ROOM) / Math.max(rows, 1)) - SURFACE_GAP
  return Math.min(Math.max(fit, CELL_MIN_HEIGHT), CELL_MAX_HEIGHT)
}

function nameEvery(columns: number, width: number | null): number {
  if (width === null) return 1
  const fits = Math.max(Math.floor((width - rowLabelWidth(width)) / COLUMN_NAME_PX), 1)
  return Math.max(Math.ceil(columns / fits), 1)
}

function Scale({ grid, format }: { grid: HeatGrid; format?: ValueFormat }) {
  return (
    <div aria-hidden className="flex items-start gap-0.5 pt-1.5 font-mono text-[10.5px] text-muted-foreground">
      {grid.edges.slice(0, -1).map((edge, step) => (
        <div key={step} className="flex w-9 flex-col gap-0.5">
          <span className="block h-2" style={{ background: rampStep(step), borderRadius: BAR_RADIUS }} />
          <span>{formatValue(edge, format)}</span>
        </div>
      ))}
      <span className="self-end">{formatValue(grid.most, format)}</span>
    </div>
  )
}

export function HeatmapChart({ grid, width, format }: { grid: HeatGrid; width: number | null; format?: ValueFormat }) {
  const { placed, marks } = useMarkTip()
  const columns = grid.columns.slice(grid.columns.length - columnsShown(grid.columns.length, width))
  const every = nameEvery(columns.length, width)
  const height = cellHeight(grid.rows.length)
  const template = `${rowLabelWidth(width)}px repeat(${columns.length}, minmax(${CELL_MIN_WIDTH}px, 1fr))`
  return (
    <>
      <div aria-hidden className="grid text-[10.5px]" style={{ gridTemplateColumns: template, gap: SURFACE_GAP }}>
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
      <Scale grid={grid} format={format} />
      <MarkTip placed={placed} />
    </>
  )
}
