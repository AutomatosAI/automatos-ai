/**
 * PRD-300, more chart kinds (14 Dec 2026) — the edits of a chart's kind, a target's ring and a figure's trend line,
 * made by hand. Pure, as ./edit.ts: each returns a NEW message, or the one given and the sentence that says why.
 * The same rules as the server's (orchestrator/services/dashboards/chart_edits.py, which Auto's change tool uses), with
 * the page's own sentences: a person reads these in Edit, so they say what the chart needs in plain words
 * (./labels-charts.ts), where the server's, written for Auto, name its feeds and shapes.
 *
 * A switch of kind keeps the chart's data, and so is allowed, only where the data is of the new kind's family and
 * its number of series is in the new kind's range:
 * - points (a series shape, or literal points): bars, lines, areas, the parts of a whole, a radar;
 * - a grid (a grid shape, or one literal series of a stacked kind): a heatmap, and one-series stacked bars or areas;
 * - pairs (a pairs shape, or a literal scatter): a scatter only.
 * The family is read from the feed each series binds to; a literal series, or one whose feed the page does not
 * declare, is of its kind's own family. No edit here changes a feed: a tile's source is said to Auto.
 */
import {
  GRID_DATA,
  PAIRS_DATA,
  POINTS_DATA,
  isChartKind,
  ruleOf,
  takesSeriesCount,
  type ChartData,
} from '@/lib/a2ui/chart-kinds'
import { CHART_KINDS, FEEDS_ROOT, type ChartKind } from '@/lib/a2ui/limits'
import { isRecord, isString } from '@/lib/described-pages/guards'
import { feedKeyOf, feedsOf, type FeedDefinition } from './document'
import { changePart, type Edited } from './edit'
import { NOT_A_CHART } from './labels'
import {
  KIND_KEEPS_GRID,
  KIND_KEEPS_PAIRS,
  KIND_NEEDS_GRID,
  KIND_NEEDS_PAIRS,
  NOT_A_FIGURE_TREND,
  NOT_A_PROGRESS_RING,
  TREND_NEEDS_DATES,
  kindSeries,
} from './labels-charts'
import type { PageComponent, PageMessage } from './types'

const CHART = 'Chart'
const STAT = 'Stat'
const PROGRESS = 'Progress'
const SCATTER: ChartKind = 'scatter'
const PATH_KEY = '@path'
const TREND_KEY = 'trend'
const RING_KEY = 'ring'
/**
 * A binding to a feed's data: `/feeds/<key>/data/<name>`, or one series of a live feed at
 * `/feeds/<key>/data/series/<n>/points`, `<n>` with no leading zero (`0` or `[1-9][0-9]*`: nothing is read at
 * `series/007/points`); the server's figure_feed.FEED_PATH and TELEMETRY_POINTS, kept the same.
 */
const FEED_PATH = new RegExp(`^/${FEEDS_ROOT}/([a-z][a-z0-9_]*)/data/(?:[^/]+|series/(?:0|[1-9][0-9]*)/points)$`)
/** The data family each feed shape gives; any other shape gives points. */
const DATA_OF_SHAPE: Readonly<Record<string, ChartData>> = { pairs: PAIRS_DATA, grid: GRID_DATA }

/** The chart's kind as written, or `bar` where it is none of the fifteen. */
export function chartKindOf(component: PageComponent): ChartKind {
  return CHART_KINDS.find((kind) => kind === component.kind) ?? CHART_KINDS[0]
}

/** The key of the feed a binding reads, or null for a literal. */
export function boundFeedKey(value: unknown): string | null {
  if (!isRecord(value) || !isString(value[PATH_KEY])) return null
  return FEED_PATH.exec(value[PATH_KEY])?.[1] ?? null
}

/** A figure's own feed: its `feed`, else the feed its `value` binding reads (the server's figure_feed.own_feed). */
function ownFeedOf(component: PageComponent): string | null {
  return feedKeyOf(component) ?? boundFeedKey(component.value)
}

/** A feed's shape kind, or null. */
function shapeKindOf(feed: FeedDefinition | undefined): string | null {
  return feed !== undefined && isRecord(feed.shape) && isString(feed.shape.kind) ? feed.shape.kind : null
}

/** A chart's series, as written. */
function seriesOf(component: PageComponent): readonly unknown[] {
  return Array.isArray(component.series) ? component.series : []
}

/** The data family a chart's own kind holds when nothing bound says otherwise. */
function ownData(component: PageComponent): ChartData {
  const rule = ruleOf(chartKindOf(component))
  return rule.orGrid && seriesOf(component).length === 1 ? GRID_DATA : rule.data
}

/** The data family of a chart: from the feeds its series bind to, else its own kind's. */
export function chartDataOf(component: PageComponent, feeds: Readonly<Record<string, FeedDefinition>>): ChartData {
  const families = seriesOf(component).map((series) => {
    const key = isRecord(series) ? boundFeedKey(series.points) : null
    const shape = key === null ? null : shapeKindOf(feeds[key])
    if (shape === null) return ownData(component)
    return DATA_OF_SHAPE[shape] ?? POINTS_DATA
  })
  return families.find((family) => family !== POINTS_DATA) ?? (families.length === 0 ? ownData(component) : POINTS_DATA)
}

/** Why `kind` does not fit a chart whose data is pairs or a grid, or null. */
function keptFamilyRefusal(data: ChartData, kind: ChartKind, count: number): string | null {
  const rule = ruleOf(kind)
  if (data === PAIRS_DATA) {
    if (kind !== SCATTER) return KIND_KEEPS_PAIRS
    return takesSeriesCount(rule, count) ? null : kindSeries(kind, rule, count)
  }
  return (rule.data === GRID_DATA || rule.orGrid) && count === 1 ? null : KIND_KEEPS_GRID
}

/** The sentence that refuses switching `component` to `kind`, or null when its data fits. */
export function kindRefusal(component: PageComponent, feeds: Readonly<Record<string, FeedDefinition>>, kind: ChartKind): string | null {
  if (component.component !== CHART || !isChartKind(kind)) return NOT_A_CHART
  const count = seriesOf(component).length
  const data = chartDataOf(component, feeds)
  if (data !== POINTS_DATA) return keptFamilyRefusal(data, kind, count)
  const rule = ruleOf(kind)
  if (rule.data === PAIRS_DATA) return KIND_NEEDS_PAIRS
  if (rule.data === GRID_DATA) return KIND_NEEDS_GRID
  return takesSeriesCount(rule, count) ? null : kindSeries(kind, rule, count)
}

/** A chart's kind, where its data fits the new kind; nothing else of the chart changes. */
export function setChartKind(message: PageMessage, id: string, kind: ChartKind): Edited {
  return changePart(message, id, (component) => kindRefusal(component, feedsOf(message), kind), (component) => ({ ...component, kind }))
}

/** `component` without `key`. */
function without(component: PageComponent, key: string): PageComponent {
  return Object.fromEntries(Object.entries(component).filter(([name]) => name !== key)) as PageComponent
}

/**
 * Whether a figure against its target is drawn as a ring. On is written `ring: true`; off is written by leaving it
 * out, as a target without it is a bar, so turning it off again changes nothing a comparison would name.
 */
export function setProgressRing(message: PageMessage, id: string, on: boolean): Edited {
  return changePart(
    message,
    id,
    (component) => (component.component === PROGRESS ? null : NOT_A_PROGRESS_RING),
    (component) => (on ? { ...without(component, RING_KEY), ring: true } : without(component, RING_KEY)),
  )
}

/** True when a figure's own feed (`ownFeedOf`) has a shape with a trend: only then can its trend line be shown. */
export function hasTrendFeed(message: PageMessage, component: PageComponent): boolean {
  const key = ownFeedOf(component)
  const shape = key === null ? undefined : feedsOf(message)[key]?.shape
  return isRecord(shape) && isRecord(shape[TREND_KEY])
}

/** The binding of a figure's trend to its own feed (`ownFeedOf`); written only once `hasTrendFeed` holds. */
function trendBinding(component: PageComponent): Readonly<Record<string, string>> {
  return { [PATH_KEY]: `/${FEEDS_ROOT}/${ownFeedOf(component)}/data/${TREND_KEY}` }
}

/**
 * Whether a figure shows its trend line. On binds `trend` to its own feed's `/data/trend`, which needs that feed's
 * shape to have a trend (the feed is never changed here); off leaves `trend` out.
 */
export function setStatTrend(message: PageMessage, id: string, on: boolean): Edited {
  return changePart(
    message,
    id,
    (component) => {
      if (component.component !== STAT) return NOT_A_FIGURE_TREND
      return !on || hasTrendFeed(message, component) ? null : TREND_NEEDS_DATES
    },
    (component) => (on ? { ...without(component, TREND_KEY), trend: trendBinding(component) } : without(component, TREND_KEY)),
  )
}
