/**
 * PRD-300, more chart kinds (14 Dec 2026) — the words a chart draws (components/dashboards/tiles/chart-*.tsx): the
 * "Other" part, the sentences a chart says when its figures cannot be drawn as its kind, the scale of a heatmap, the
 * "Showing" lines of a cut chart (and of one that draws fewer of a telemetry feed's series than it answered), the line
 * under a whole or a funnel that cannot draw its values at zero or below, the phrases of every kind's text alternative, the headers of a chart's table of
 * figures and the tile menu's "Show the figures". `chartAlt` and `partAlt` moved here from ./labels.ts. The kind's own
 * words (`CHART_KIND_ALT`, `CHART_KIND_WORDS`) stay in ./labels.ts.
 */

// ===== The parts of a whole, a pie, a donut, a treemap =====

/** The part the smaller parts fold into, past the colours a chart has. */
export const OTHER_PART = 'Other'
/** "Other (3 more)": the folded part, saying how many it holds. */
export function otherParts(count: number): string {
  return `${OTHER_PART} (${count} more)`
}

// ===== Text alternatives =====

/** A chart's text alternative: "Orders by day, 27 Nov to 10 Dec: bar chart", or without the span. */
export function chartAlt(label: string, kind: string, span: readonly [string, string] | null): string {
  return span === null ? `${label}: ${kind}` : `${label}, ${span[0]} to ${span[1]}: ${kind}`
}
/** One part of a whole for a screen reader: "Coffee 42%". */
export function partAlt(label: string, share: string): string {
  return `${label} ${share}`
}
/** A kind and its parts: "pie chart: Coffee 42%, Tea 18%". */
export function partsAlt(kind: string, parts: readonly string[]): string {
  return parts.length === 0 ? kind : `${kind}: ${parts.join(', ')}`
}
/** A funnel's stage: "Visited 1,200, 100% of the first". */
export function stageAlt(label: string, shown: string, share: string): string {
  return `${label} ${shown}, ${share} of the first`
}
/** "stacked bar chart of 3 series". */
export function ofSeries(kind: string, count: number): string {
  return `${kind} of ${count} series`
}
/** "radar chart of 6 categories". */
export function ofCategories(kind: string, count: number): string {
  return `${kind} of ${count} categories`
}
/** "scatter of 240 points". */
export function ofPoints(kind: string, count: number): string {
  return `${kind} of ${count} points`
}
/** "heatmap of 7 rows and 24 columns, from 0 to 48". */
export function ofCells(kind: string, rows: number, columns: number, least: string, most: string): string {
  return `${kind} of ${rows} rows and ${columns} columns, from ${least} to ${most}`
}
/** A Stat's trend line: "Trend, 28 Sep to 14 Dec: from 120 to 186". */
export function trendAlt(first: string, last: string, from: string, to: string): string {
  return `Trend, ${first} to ${last}: from ${from} to ${to}`
}

// ===== When the figures cannot be drawn as the chart's kind =====

export const NEEDS_TWO_SERIES = 'This chart compares two or more series, and its figures hold one.'
export const RADAR_NEEDS_THREE = 'A radar needs at least three categories, and these figures have fewer.'
export const SCATTER_NEEDS_PAIRS = 'No point here is a pair of numbers, so there is nothing to plot.'
export const HEATMAP_NEEDS_CELLS = 'No figure here has a row and a column, so there is no cell to colour.'
export const NO_WHOLE = 'No figure here is above zero, so there is no whole to divide.'
/** Under a part of a whole or a funnel that holds values at zero or below, which it cannot draw: "2 values at zero
 * or below are not drawn: a part needs a value above zero." "Show the figures" still lists them. */
export function notDrawn(count: number): string {
  return count === 1
    ? '1 value at zero or below is not drawn: a part needs a value above zero.'
    : `${count} values at zero or below are not drawn: a part needs a value above zero.`
}

// ===== Cut charts and the heatmap's scale =====

/** "Showing 24 of 31 columns": a heatmap too narrow for every column keeps the newest. */
export function showingColumns(count: number, total: number): string {
  return `Showing ${count} of ${total} columns`
}
/** "Showing 1 of 3 series": a chart that draws fewer of a telemetry feed's series than its query answered. "Series",
 * not "lines": true for bars and areas too. "Showing 1 of 20 or more series" when the server cut the answer (`cut`). */
export function showingSeries(count: number, total: number, cut: boolean): string {
  return cut ? `Showing ${count} of ${total} or more series` : `Showing ${count} of ${total} series`
}
/** The heatmap's scale, for a screen reader. */
export const HEATMAP_SCALE = 'Scale, from least to most'
/** A heatmap too wide for its tile scrolls sideways: the name of the part a keyboard scrolls. */
export const HEATMAP_SCROLLS = 'Heatmap cells, scroll sideways for every column'
/** One step of the scale: "12 to 24". */
export function scaleStep(from: string, to: string): string {
  return `${from} to ${to}`
}
/** A heatmap cell's readout title: "Refunds · Mon". */
export function cellTitle(row: string, column: string): string {
  return `${row} · ${column}`
}
/** "and 40 more": the screen reader's table, past its last row. */
export function andMore(count: number): string {
  return `and ${count} more`
}

// ===== The table of a chart's figures =====

/** The tile menu's item that swaps the chart for its figures, and back. */
export const SHOW_FIGURES = 'Show the figures'
export const SHOW_CHART = 'Show the chart'
/** The table's headers, by what a row is. */
export const FIGURE_HEADS = Object.freeze({
  point: 'Point',
  part: 'Part',
  stage: 'Stage',
  category: 'Category',
  series: 'Series',
  name: 'Name',
  across: 'Across',
  up: 'Up',
  column: 'Column',
  row: 'Row',
  share: 'Share',
})
