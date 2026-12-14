/**
 * PRD-300, more chart kinds (14 Dec 2026) — what each of a Chart's fifteen kinds takes: how many series, which data
 * (points, pairs of numbers, or a grid of rows and columns), whether one series whose points carry a `group` may
 * stand in for several, and whether its series must measure one thing (one scale, never a second axis).
 *
 * The TypeScript twin of the server's table (orchestrator/services/a2ui_pages/chart_kinds.py). The contract file
 * orchestrator/contracts/a2ui-chart-kinds.json holds the two to each other (./__tests__/chart-kinds-contract.test.ts).
 * Pure: no React, no library, so the edits of a page and its renderers read the same rules. Words live in
 * ../dashboards/labels-charts.ts, never here.
 */
import { CHART_KINDS, POINTS_MAX, TREND_POINTS_MAX, type ChartKind } from './limits'

/** The data a kind draws: points `{x, y}`, pairs of numbers (a scatter) or a grid of cells (a heatmap). */
export const POINTS_DATA = 'points'
export const PAIRS_DATA = 'pairs'
export const GRID_DATA = 'grid'
export const CHART_DATA = [POINTS_DATA, PAIRS_DATA, GRID_DATA] as const
export type ChartData = (typeof CHART_DATA)[number]

/** One kind's rules, as the contract writes them. */
export interface ChartKindRule {
  readonly name: ChartKind
  /** The fewest and the most series it takes. */
  readonly least: number
  readonly most: number
  readonly data: ChartData
  /** It may instead take ONE series bound to a grid shape, whose points carry a `group` (the stacked kinds). */
  readonly orGrid: boolean
  /** Its series must measure the same thing: one scale, never a second axis. */
  readonly oneScale: boolean
}

type RuleFields = Omit<ChartKindRule, 'name'>

const ONE: Pick<RuleFields, 'least' | 'most'> = { least: 1, most: 1 }
const UP_TO_FIVE: Pick<RuleFields, 'least' | 'most'> = { least: 1, most: 5 }
const TWO_TO_FIVE: Pick<RuleFields, 'least' | 'most'> = { least: 2, most: 5 }
const UP_TO_THREE: Pick<RuleFields, 'least' | 'most'> = { least: 1, most: 3 }
const PLAIN: Pick<RuleFields, 'orGrid' | 'oneScale'> = { orGrid: false, oneScale: false }
const ONE_SCALE: Pick<RuleFields, 'orGrid' | 'oneScale'> = { orGrid: false, oneScale: true }
const STACKED: Pick<RuleFields, 'orGrid' | 'oneScale'> = { orGrid: true, oneScale: true }

/** Every kind's rules; a `Record`, so a kind added to the catalogue without its rules does not compile. */
const RULES: Readonly<Record<ChartKind, RuleFields>> = {
  bar: { ...UP_TO_FIVE, data: POINTS_DATA, ...PLAIN },
  line: { ...UP_TO_FIVE, data: POINTS_DATA, ...PLAIN },
  area: { ...UP_TO_FIVE, data: POINTS_DATA, ...PLAIN },
  parts: { ...UP_TO_FIVE, data: POINTS_DATA, ...PLAIN },
  'bar-horizontal': { ...UP_TO_FIVE, data: POINTS_DATA, ...PLAIN },
  'bar-stacked': { ...TWO_TO_FIVE, data: POINTS_DATA, ...STACKED },
  'bar-line': { ...TWO_TO_FIVE, data: POINTS_DATA, ...ONE_SCALE },
  'area-stacked': { ...TWO_TO_FIVE, data: POINTS_DATA, ...STACKED },
  pie: { ...ONE, data: POINTS_DATA, ...PLAIN },
  donut: { ...ONE, data: POINTS_DATA, ...PLAIN },
  treemap: { ...ONE, data: POINTS_DATA, ...PLAIN },
  funnel: { ...ONE, data: POINTS_DATA, ...PLAIN },
  radar: { ...UP_TO_THREE, data: POINTS_DATA, ...ONE_SCALE },
  scatter: { ...UP_TO_THREE, data: PAIRS_DATA, ...PLAIN },
  heatmap: { ...ONE, data: GRID_DATA, ...PLAIN },
}

/** The fifteen kinds' rules, in the catalogue's order. */
export const CHART_KIND_RULES: readonly ChartKindRule[] = CHART_KINDS.map((name) => Object.freeze({ name, ...RULES[name] }))

/** The feed shapes that give each kind of data (chart_fit.py SHAPES_FOR_DATA). */
export const SHAPES_FOR_DATA: Readonly<Record<ChartData, readonly string[]>> = {
  points: ['series'],
  pairs: ['pairs'],
  grid: ['grid'],
}

/** The keys a point may carry: `x` and `y` always, `group` and `label` optional (catalogue.py POINT). */
export const POINT_KEYS = ['x', 'y', 'group', 'label'] as const

/** The caps of the new shapes and of a Stat's trend (the contract's `limits`). */
export const CHART_LIMITS = Object.freeze({
  /** A trend shape gives exactly 12 buckets, ending with the one that holds now. */
  trendPoints: 12,
  /** A Stat's `trend` holds at most 31 points. */
  trendPointsMax: TREND_POINTS_MAX,
  /** A pairs shape keeps the first 500 points: a chart's own cap on points. */
  pairsMax: POINTS_MAX,
  /** A grid shape keeps the newest 31 columns and the 12 largest rows. */
  gridColumnsMax: 31,
  gridGroupsMax: 12,
})

/** A kind's rules. */
export function ruleOf(kind: ChartKind): ChartKindRule {
  return CHART_KIND_RULES.find((rule) => rule.name === kind) ?? CHART_KIND_RULES[0]
}

/** True for one of the fifteen kinds. */
export function isChartKind(value: unknown): value is ChartKind {
  return CHART_KINDS.some((kind) => kind === value)
}

/** True when `count` series is within the kind's range. */
export function takesSeriesCount(rule: ChartKindRule, count: number): boolean {
  return count >= rule.least && count <= rule.most
}

/** The four groups of the kind chooser, each with its kinds in the order the chooser lists them. */
export const CHART_KIND_GROUPS = [
  { key: 'bars', kinds: ['bar', 'bar-horizontal', 'bar-stacked', 'bar-line'] },
  { key: 'lines', kinds: ['line', 'area', 'area-stacked'] },
  { key: 'parts', kinds: ['parts', 'pie', 'donut', 'treemap', 'funnel'] },
  { key: 'spread', kinds: ['radar', 'scatter', 'heatmap'] },
] as const satisfies readonly { readonly key: string; readonly kinds: readonly ChartKind[] }[]
export type ChartKindGroup = (typeof CHART_KIND_GROUPS)[number]['key']
