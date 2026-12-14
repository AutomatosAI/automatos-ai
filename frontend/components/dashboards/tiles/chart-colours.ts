/**
 * PRD-300 §5.2 — the colours a chart draws in, every one a theme token named by its meaning, never a hex and never a
 * colour made up in code (the 14 Dec 2026 ruling 8). Pure.
 *
 * - Categorical: series and parts take `chart-1` to `chart-5` in order, never cycled. What goes past the fifth folds
 *   into "Other" (./chart-folds.ts), drawn in `muted-foreground`, the quiet ink: a colour never repeats, because a
 *   repeated colour says two things are the same.
 * - Sequential (a heatmap): one hue, `chart-1`, at five stepped alphas over the card, `hsl(var(--chart-1) / a)`, the
 *   form Tailwind's own alpha takes. On a light card more ink is darker, on a dark card brighter.
 * - Ordinal (a funnel's stages): `chart-1` from full down to a floor that keeps it readable, the first stage darkest.
 * - `colourEachBar` (12 Dec): a bar chart of one series may colour each bar, in order, in the colours the parts of a
 *   whole take; past five bars it draws one colour, never cycled (the 14 Dec ruling 6). Off, on another kind, or with
 *   two or more series (each series is then its own colour), it is ignored.
 */
import type { ChartKind } from '@/lib/a2ui/limits'

import { rowsOf, type ChartSeries } from './chart-data'

/** The series colours, in order: the theme's chart tokens. */
export const SERIES_COLOURS: readonly string[] = [
  'hsl(var(--chart-1))',
  'hsl(var(--chart-2))',
  'hsl(var(--chart-3))',
  'hsl(var(--chart-4))',
  'hsl(var(--chart-5))',
]
const OTHER_TOKEN = '--muted-foreground'
/** The colour of "Other": the quiet ink, never a sixth hue. */
export const OTHER_COLOUR = `hsl(var(${OTHER_TOKEN}))`
/** The card a chart sits on: the 2 px gap between touching marks and the ring round a dot. */
export const SURFACE_COLOUR = 'hsl(var(--card))'
/** The one hue of a sequential or ordinal scale. */
const SCALE_TOKEN = '--chart-1'
/** The heatmap's five steps, least to most. */
export const RAMP_ALPHAS: readonly number[] = [0.14, 0.32, 0.5, 0.72, 1]
/** A funnel's last stage is never lighter than this, so it stays readable on the card. */
const ORDINAL_FLOOR = 0.45
const FULL = 1

/** The colour of the series or part at `index`, never cycled: past the fifth, the colour of "Other". */
export function colourAt(index: number): string {
  return SERIES_COLOURS[index] ?? OTHER_COLOUR
}

/** A series' colour: its place in order, or "Other"'s when it holds the folded ones. */
export function seriesColour(one: Pick<ChartSeries, 'other'>, index: number): string {
  return one.other === true ? OTHER_COLOUR : colourAt(index)
}

/** The scale's hue at an alpha: `hsl(var(--chart-1) / 0.5)`. */
export function scaleColour(alpha: number): string {
  return `hsl(var(${SCALE_TOKEN}) / ${alpha})`
}

/** "Other" at an alpha: a wash of the quiet ink. */
export function otherWash(alpha: number): string {
  return `hsl(var(${OTHER_TOKEN}) / ${alpha})`
}

/** The heatmap's step `step` (0 to 4), least to most. */
export function rampStep(step: number): string {
  const at = Math.min(Math.max(step, 0), RAMP_ALPHAS.length - 1)
  return scaleColour(RAMP_ALPHAS[at])
}

/** A funnel's stage `index` of `count`: full at the first, down to the floor at the last. */
export function ordinalStep(index: number, count: number): string {
  if (count <= 1) return scaleColour(FULL)
  const alpha = FULL - ((FULL - ORDINAL_FLOOR) * index) / (count - 1)
  return scaleColour(Math.round(alpha * 100) / 100)
}

/** The fill of each bar in order when a bar chart colours each bar (module docstring), or null when its bars take their
 * series' colour: off, another kind, two or more series, or more bars than there are colours. */
export function barFillsOf(kind: ChartKind, series: readonly ChartSeries[], colourEachBar: boolean | undefined): readonly string[] | null {
  if (colourEachBar !== true || kind !== 'bar' || series.length !== 1) return null
  const rows = rowsOf(series)
  if (rows.length > SERIES_COLOURS.length) return null
  return rows.map((_row, index) => SERIES_COLOURS[index])
}
