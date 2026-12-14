/**
 * PRD-300, more chart kinds (14 Dec 2026) — the page's table of chart kinds held to the contract file the server's
 * table is held to (orchestrator/contracts/a2ui-chart-kinds.json; a backend test holds it to chart_kinds.py and
 * chart_edits.py): the fifteen kinds in order with their series, data and flags, the shapes for each data, the point's
 * keys and the limits. Then the schemas: every kind, a point's `group` and `label`, a Stat's `trend` and a Progress's
 * `ring`, and a page saved before any of them.
 *
 * The file holds exactly kinds, shapes, point_keys and limits, and the test reads only those. Refusal sentences are
 * not in it: the server's are written for Auto, who changes where a tile reads from, and the page refuses the same
 * switches in a person's own words (lib/dashboards/labels-charts.ts); lib/dashboards/__tests__/chart-edit.test.ts
 * holds the page's.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { ChartApi, ProgressApi, StatApi } from '../apis'
import { CHART_KIND_RULES, CHART_LIMITS, POINT_KEYS, SHAPES_FOR_DATA } from '../chart-kinds'
import { CHART_KINDS, TREND_POINTS_MAX } from '../limits'

const CONTRACT = path.resolve(__dirname, '..', '..', '..', '..', 'orchestrator', 'contracts', 'a2ui-chart-kinds.json')

interface ContractKind {
  readonly name: string
  readonly series: readonly number[]
  readonly data: string
  readonly or_grid: boolean
  readonly one_scale: boolean
}

interface Contract {
  readonly kinds: readonly ContractKind[]
  readonly shapes: Readonly<Record<string, readonly string[]>>
  readonly point_keys: readonly string[]
  readonly limits: Readonly<Record<string, number>>
}

function readContract(): Contract {
  const parsed: unknown = JSON.parse(readFileSync(CONTRACT, 'utf8'))
  if (typeof parsed !== 'object' || parsed === null || !Array.isArray((parsed as Contract).kinds)) {
    throw new Error('the contract file has no kinds')
  }
  return parsed as Contract
}

const contract = readContract()
const at = (key: string, field = 'points') => ({ '@path': `/feeds/${key}/data/${field}` })
const chartOf = (kind: string, points: unknown) => ({ label: 'Made up', kind, series: [{ label: 'Made up', points }] })

describe('the chart kinds and the contract file', () => {
  it('hold the same fifteen kinds, in the same order', () => {
    expect(CHART_KINDS).toHaveLength(15)
    expect(contract.kinds.map((kind) => kind.name)).toEqual([...CHART_KINDS])
    expect(CHART_KIND_RULES.map((rule) => rule.name)).toEqual([...CHART_KINDS])
  })

  it('give each kind the same series, data and flags', () => {
    const ours = CHART_KIND_RULES.map((rule) => ({
      name: rule.name,
      series: [rule.least, rule.most],
      data: rule.data,
      or_grid: rule.orGrid,
      one_scale: rule.oneScale,
    }))
    expect(ours).toEqual(contract.kinds)
  })

  it('give the same shapes for each data, the same point keys and the same limits', () => {
    expect(SHAPES_FOR_DATA).toEqual(contract.shapes)
    expect([...POINT_KEYS]).toEqual(contract.point_keys)
    expect({
      trend_points: CHART_LIMITS.trendPoints,
      trend_points_max: CHART_LIMITS.trendPointsMax,
      pairs_max: CHART_LIMITS.pairsMax,
      grid_columns_max: CHART_LIMITS.gridColumnsMax,
      grid_groups_max: CHART_LIMITS.gridGroupsMax,
    }).toEqual(contract.limits)
  })
})

describe('the schemas of the new kinds and properties', () => {
  it('take every kind, and no other', () => {
    for (const kind of CHART_KINDS) expect(ChartApi.schema.safeParse(chartOf(kind, at('sales'))).success).toBe(true)
    expect(ChartApi.schema.safeParse(chartOf('columns', at('sales'))).success).toBe(false)
  })

  it("take a point's group and label, and no other key", () => {
    expect(ChartApi.schema.safeParse(chartOf('heatmap', [{ x: 'Mon', y: 4, group: '09:00' }])).success).toBe(true)
    expect(ChartApi.schema.safeParse(chartOf('scatter', [{ x: 12, y: 340, label: 'Shop one' }])).success).toBe(true)
    expect(ChartApi.schema.safeParse(chartOf('bar', [{ x: 'Mon', y: 4, colour: 'red' }])).success).toBe(false)
    expect(ChartApi.schema.safeParse(chartOf('bar', [{ x: 'Mon', y: 4, group: true }])).success).toBe(false)
  })

  it("take a Stat's trend as points or a binding, at most 31 points", () => {
    const stat = { label: 'Orders', value: at('orders', 'value'), feed: 'orders' }
    expect(StatApi.schema.safeParse({ ...stat, trend: at('orders', 'trend') }).success).toBe(true)
    const points = Array.from({ length: TREND_POINTS_MAX + 1 }, (_, index) => ({ x: `w${index}`, y: index }))
    expect(StatApi.schema.safeParse({ ...stat, trend: points.slice(0, TREND_POINTS_MAX) }).success).toBe(true)
    expect(StatApi.schema.safeParse({ ...stat, trend: points }).success).toBe(false)
  })

  it("take a Progress's ring as a plain boolean, never a binding", () => {
    const progress = { label: 'Sign-ups', value: at('s', 'value'), of: 500, feed: 's' }
    expect(ProgressApi.schema.safeParse({ ...progress, ring: true }).success).toBe(true)
    expect(ProgressApi.schema.safeParse({ ...progress, ring: at('s', 'ring') }).success).toBe(false)
  })

  it('still take a page saved before them: the four old kinds, a Stat and a Progress without the new keys', () => {
    for (const kind of ['bar', 'line', 'area', 'parts']) {
      expect(ChartApi.schema.safeParse({ ...chartOf(kind, at('sales')), colourEachBar: true, width: 'half' }).success).toBe(true)
    }
    expect(StatApi.schema.safeParse({ label: 'Orders', value: 12, change: 3, good: 'up' }).success).toBe(true)
    expect(ProgressApi.schema.safeParse({ label: 'Goal', value: 3, of: 10, unit: 'deals' }).success).toBe(true)
  })
})
