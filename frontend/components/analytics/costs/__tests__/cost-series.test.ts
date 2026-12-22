/** The lines of the LLM & Costs chart: which it draws, what its legend names and where its axis ends. */
import { describe, expect, it } from 'vitest'

import type { DailyCost } from '../cost-data'
import { axisTop, LEGEND_SHOWN, legendOf, trendOf } from '../cost-series'

const KEYS = ['one@a', 'two@a', 'three@a', 'four@a', 'five@a', 'six@a']

function daily(cost: (index: number) => number): DailyCost {
  const day = (date: string) => ({ date, ...Object.fromEntries(KEYS.map((key, index) => [key, cost(index)])) })
  return {
    models: KEYS,
    routes: [{ key: 'one@a', model_id: 'vendor/one', provider: 'a', provider_label: 'Provider A', billing: 'metered', label: '', total_cost: 0, total_tokens: 0, request_count: 0 }],
    series: [day('2026-01-01'), day('2026-01-02')],
  }
}

describe('the cost of each day', () => {
  it('has a line for each model, by its short name and who served it', () => {
    const { series, days } = trendOf(daily((index) => index), [])
    expect(series).toHaveLength(KEYS.length)
    expect(series[0]).toMatchObject({ key: 'one@a', label: 'one · Provider A', total: 0 })
    expect(series[5].total).toBe(10)
    expect(days).toHaveLength(2)
  })

  it('is one line for all the models where the days are not split', () => {
    const trend = trendOf(undefined, [{ date: '2026-01-01', total_cost: 1.2 }, { date: '2026-01-02', total_cost: 0.3 }])
    expect(trend.series).toEqual([expect.objectContaining({ key: 'total_cost', label: 'Daily cost', total: 1.5 })])
    expect(axisTop(trend)).toBe(1.5)
  })

  it('is nothing when nothing was spent', () => {
    expect(trendOf(undefined, []).series).toEqual([])
    expect(axisTop(trendOf(daily(() => 0), []))).toBe(1)
  })

  it('names the costliest few in the legend, and counts the rest', () => {
    const { shown, rest } = legendOf(trendOf(daily((index) => index), []))
    expect(shown.map(({ key }) => key)).toEqual(['six@a', 'five@a', 'four@a', 'three@a'])
    expect(shown).toHaveLength(LEGEND_SHOWN)
    expect(rest).toHaveLength(2)
  })
})
