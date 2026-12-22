/**
 * PRD-300, more chart kinds (14 Dec 2026) — the footer under a chart that draws fewer figures than it holds: bars across
 * past twelve categories, a radar past twelve, a funnel past eight stages, a scatter of one series whose feed held more
 * points than it gave (its shaped data's `total`), a heatmap too narrow for every date column. A whole that folds into "Other" needs
 * none: Other says how many it holds. Pure.
 *
 * Telemetry follow-up (15 Dec 2026): a chart that binds fewer series than its feed's query answered (a telemetry series
 * answer's `series` list, the only shaped data that holds one) says "Showing 1 of 3 series", when its kind has no note
 * of its own. A chat card checks one series at its trial; the query may answer more later. The chart's view also puts
 * this note under its table of figures (./chart-view.tsx), which holds the drawn series only. It is said only when every
 * series of the chart is bound to the tile's own feed (the component's raw `series`, read by the Chart's implementation
 * in lib/a2ui/implementations.tsx): a series from another feed, or one written into the page, is not one of the feed's,
 * so the count would be wrong. The server keeps at most `TELEMETRY_SERIES_MOST` series of an answer, so a list that
 * long reads "of 20 or more".
 *
 * A part of a whole (parts, pie, donut, treemap) or a funnel draws only values above zero: one that holds values at
 * zero or below says how many it does not draw and why (`notDrawn`); a funnel past eight stages says both, its cut
 * first. Its "Show the figures" still lists every value (./chart-figures.ts).
 */
import type { ChartKind } from '@/lib/a2ui/limits'
import { showing } from '@/lib/dashboards/labels'
import { notDrawn, showingColumns, showingSeries } from '@/lib/dashboards/labels-chart-view'
import type { FeedData } from '@/lib/dashboards/types'

import { HORIZONTAL_MOST } from './chart-cartesian'
import { hasPoints, xsOf, type ChartSeries } from './chart-data'
import { FUNNEL_MOST, funnelStages, gridOf, notDrawnCount } from './chart-folds'
import { columnFit } from './chart-heatmap-fit'
import { RADAR_MOST } from './chart-unfit'
import { totalOf } from './table-data'

/** The most series the server keeps of a telemetry answer: it mirrors `results[:20]` in `_shape_prometheus_range` of
 * orchestrator/services/dashboards/telemetry/adapters.py (Loki's metric series go through it too). A test there holds
 * the cut at this number. */
export const TELEMETRY_SERIES_MOST = 20

type Note = (series: readonly ChartSeries[], width: number | null, data: FeedData | null | undefined) => string | null

function cutAt(most: number): Note {
  return (series) => {
    const all = xsOf(series).length
    return all > most ? showing(most, all) : null
  }
}

/** Between two notes a chart says at once. */
const NOTE_GAP = ' · '

/** The values at zero or below a whole or a funnel does not draw, or null when it draws them all. */
const notDrawnNote: Note = (series) => {
  const count = notDrawnCount(series)
  return count > 0 ? notDrawn(count) : null
}

function joined(notes: readonly (string | null)[]): string | null {
  const said = notes.filter((note): note is string => note !== null)
  return said.length === 0 ? null : said.join(NOTE_GAP)
}

const NOTES: Readonly<Partial<Record<ChartKind, Note>>> = {
  'bar-horizontal': cutAt(HORIZONTAL_MOST),
  radar: cutAt(RADAR_MOST),
  parts: notDrawnNote,
  pie: notDrawnNote,
  donut: notDrawnNote,
  treemap: notDrawnNote,
  funnel: (series, width, data) => {
    const { inAll } = funnelStages(series)
    return joined([inAll > FUNNEL_MOST ? showing(FUNNEL_MOST, inAll) : null, notDrawnNote(series, width, data)])
  },
  scatter: (series, _width, data) => {
    // The feed's `total` is one feed's: it says nothing true of several series, each from its own feed.
    if (series.length !== 1) return null
    const given = series[0].points.length
    const total = totalOf(data)
    return total !== null && total > given ? showing(given, total) : null
  },
  heatmap: (series, width) => {
    const columns = gridOf(series)?.columns ?? []
    const { shown } = columnFit(columns, width)
    return shown < columns.length ? showingColumns(shown, columns.length) : null
  },
}

/** "Showing 1 of 3 series" when every series of the chart is bound to the tile's own feed (`onOwnFeed`) and that
 * feed's data holds a `series` list longer than the series the chart draws, else null; "of 20 or more" when the list
 * is as long as the server keeps. `data` may be null or hold anything: only a list counts. A chart with nothing to draw
 * (its tile's state line says why) says nothing. */
export function seriesNoteOf(series: readonly ChartSeries[], data: FeedData | null | undefined, onOwnFeed: boolean): string | null {
  const answered = data?.series
  if (!onOwnFeed || !Array.isArray(answered) || !hasPoints(series)) return null
  if (answered.length <= series.length) return null
  return showingSeries(series.length, answered.length, answered.length >= TELEMETRY_SERIES_MOST)
}

/** The chart's footer, or null when it draws every figure it holds: its kind's own note first, else the series note
 * (said only when `onOwnFeed`, every series bound to the tile's own feed). */
export function chartNoteOf(
  kind: ChartKind,
  series: readonly ChartSeries[],
  width: number | null,
  data: FeedData | null | undefined,
  onOwnFeed = false,
): string | null {
  return NOTES[kind]?.(series, width, data) ?? seriesNoteOf(series, data, onOwnFeed)
}
