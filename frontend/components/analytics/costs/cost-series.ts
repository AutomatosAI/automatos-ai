/** The lines of the cost chart, from the days as the server counts them. */
import { shortenModelName } from '@/lib/analytics-usage'
import type { CostData, DailyCost } from './cost-data'
import { colourAt } from './spend-parts'

export interface TrendSeries {
  readonly key: string
  readonly label: string
  readonly colour: string
  readonly total: number
}

export interface Trend {
  /** One row for each day, with the cost of each series under its key. The chart library takes it as it is. */
  readonly days: Array<Record<string, unknown>>
  readonly series: readonly TrendSeries[]
}

/** The legend names the costliest few: twenty dots over two lines say nothing at a glance. */
export const LEGEND_SHOWN = 4
/** The top of the axis is a round half dollar, so its five marks are round too. */
const AXIS_STEP = 0.5
const TOTAL_KEY = 'total_cost'

function amount(day: Record<string, unknown>, key: string): number {
  const value = day[key]
  return typeof value === 'number' ? value : 0
}

function totalOver(days: Trend['days'], key: string): number {
  return days.reduce((sum, day) => sum + amount(day, key), 0)
}

/** One line for each model on the provider that served it. */
function byModel(daily: DailyCost): Trend {
  const names = new Map((daily.routes ?? []).map((route) => [route.key, `${shortenModelName(route.model_id)} · ${route.provider_label}`]))
  return {
    days: daily.series,
    series: daily.models.map((key, index) => ({
      key, label: names.get(key) ?? shortenModelName(key), colour: colourAt(index), total: totalOver(daily.series, key),
    })),
  }
}

/** One line for each model; one line for all of them where the days are not split by model. */
export function trendOf(daily: DailyCost | undefined, costTrend: CostData['costTrend']): Trend {
  if (daily && daily.series?.length > 0) return byModel(daily)
  if (costTrend.length === 0) return { days: [], series: [] }
  return { days: costTrend, series: [{ key: TOTAL_KEY, label: 'Daily cost', colour: colourAt(0), total: totalOver(costTrend, TOTAL_KEY) }] }
}

/** The costliest lines, and the names of the rest. */
export function legendOf({ series }: Trend): { readonly shown: readonly TrendSeries[]; readonly rest: readonly TrendSeries[] } {
  const ranked = [...series].sort((a, b) => b.total - a.total)
  return { shown: ranked.slice(0, LEGEND_SHOWN), rest: ranked.slice(LEGEND_SHOWN) }
}

/** The highest day of any line, rounded up; 1 when nothing cost anything. */
export function axisTop({ days, series }: Trend): number {
  const peak = Math.max(0, ...days.flatMap((day) => series.map(({ key }) => amount(day, key))))
  return peak > 0 ? Math.ceil(peak / AXIS_STEP) * AXIS_STEP : 1
}
