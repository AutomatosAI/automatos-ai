/**
 * PRD-300, more chart kinds (14 Dec 2026) — the words of choosing a chart's kind and of a figure's and a target's new
 * options: the kind chooser's groups, the sentences that refuse a kind, a ring or a trend line, and the options in a
 * tile's More. Split from ./labels.ts (which keeps each kind's name, `CHART_KIND_WORDS`); the same rules hold: plain
 * words, British spelling, a sentence with a name in it is a function. The renderers' words are
 * ./labels-chart-view.ts.
 *
 * The refusals are the page's own, in a person's words: the server refuses the same switches (chart_edits.py, the
 * same rules from the same table) with sentences written for Auto, which name its feeds and shapes.
 */
import type { ChartKind } from '@/lib/a2ui/limits'
import type { ChartKindGroup, ChartKindRule } from '@/lib/a2ui/chart-kinds'

// ===== The kind chooser =====
/** The chooser's four groups. */
export const CHART_KIND_GROUP_WORDS: Readonly<Record<ChartKindGroup, string>> = {
  bars: 'Bars',
  lines: 'Lines and areas',
  parts: 'Parts of a whole',
  spread: 'Spread and pattern',
}

/** A kind as a sentence names it, in the middle of one: "a pie", "stacked bars" (the server's `said` words too). */
export const CHART_KIND_SAID: Readonly<Record<ChartKind, string>> = {
  bar: 'bars',
  line: 'lines',
  area: 'an area',
  parts: 'a divided bar',
  'bar-horizontal': 'bars across',
  'bar-stacked': 'stacked bars',
  'bar-line': 'bars and a line',
  'area-stacked': 'stacked areas',
  pie: 'a pie',
  donut: 'a donut',
  treemap: 'a treemap',
  funnel: 'a funnel',
  radar: 'a radar',
  scatter: 'a scatter',
  heatmap: 'a heatmap',
}

const ONE_SET = 'one set of figures'
const OR_GROUPED = ', or one set split into groups'

/** How many sets of figures a kind shows: "one set of figures", "1 to 3 sets of figures", "2 to 5 sets of figures, or one set split into groups". */
export function seriesTakes(rule: ChartKindRule): string {
  const range = rule.least === 1 && rule.most === 1 ? ONE_SET : `${rule.least} to ${rule.most} sets of figures`
  return rule.orGrid ? `${range}${OR_GROUPED}` : range
}

// ===== Why a kind, a ring or a trend line is refused, in Edit =====
// A person's words, not the server's: the server's sentences (orchestrator/services/dashboards/chart_edits.py) are
// written for Auto, who changes where a tile reads from; a person in Edit cannot, so these say what the chart needs
// and to ask Auto. They name a tile's source as the rest of the page does, never a feed, a shape or a key.

/** A kind named as one thing ("a pie") takes "shows"; one named as many ("stacked bars") takes "show". */
const ONE_THING = /^an? /

/** "A pie shows one set of figures, and this chart shows 2: choose bars, lines or an area, or ask Auto." */
export function kindSeries(kind: ChartKind, rule: ChartKindRule, count: number): string {
  const said = CHART_KIND_SAID[kind]
  const shows = ONE_THING.test(said) ? 'shows' : 'show'
  return `${said.charAt(0).toUpperCase()}${said.slice(1)} ${shows} ${seriesTakes(rule)}, and this chart shows ${count}: choose bars, lines or an area, or ask Auto.`
}
export const KIND_NEEDS_PAIRS =
  "A scatter needs two numbers for each point, and this tile's source gives one figure for each name or date: ask Auto to change where this tile reads from."
export const KIND_NEEDS_GRID =
  "A heatmap needs figures by row and by column, and this tile's source gives one list: ask Auto to change where this tile reads from."
export const KIND_KEEPS_PAIRS = "This tile's source gives two numbers for each point, so it stays a scatter: ask Auto for another chart."
export const KIND_KEEPS_GRID =
  "This tile's source gives figures by row and by column, so it can be a heatmap, stacked bars or stacked areas: ask Auto for another chart."
export const NOT_A_PROGRESS_RING = 'Only a figure against its target can be drawn as a ring.'
export const NOT_A_FIGURE_TREND = 'Only a figure has a trend line.'
export const TREND_NEEDS_DATES = "This figure's source does not count by date, so it has no trend line: ask Auto to add one."

// ===== The options in a tile's More =====
export const RING_FIELD = 'How the share is drawn'
export const RING_WORDS = { bar: 'Bar', ring: 'Ring' } as const
export const TREND_FIELD = 'Trend line'
export const TREND_WORDS = { shown: 'Shown', hidden: 'Hidden' } as const
/** Under a figure whose source gives no trend: the way to one is Auto. */
export const TREND_ASK_AUTO = "This figure's source gives no trend. Ask Auto to add one."

// ===== The components page (components/dashboards/tiles/components-page/sample-charts.ts) =====
export const CHART_KINDS_CAPTION = 'Every other kind of chart, laid out by width'
export const CHART_STATES_CAPTION = 'On a pie and a heatmap, as a manager sees them'
export const CHART_UNFIT_CAPTION = 'Figures a chart cannot draw as its kind: it says why'
