/**
 * PRD-300, more chart kinds (14 Dec 2026, ruling 4) — "Show the figures": every chart's menu, for anyone, swaps the
 * chart for a table of its figures in place, drawn by the Table's own view, and "Show the chart" swaps it back. A tile
 * with no figures to show, and a figure, a list or a table, never offer it. The table holds every value, by kind.
 * The chart library is stood in for and every tile is measured at a fixed width. Telemetry follow-up (15 Dec 2026): drawn
 * through the Chart's implementation, the note that a chart draws fewer of its feed's series than the query answered
 * stands under the chart and its table only when every series is bound to the tile's own feed.
 */
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { tileMenu } from '@/lib/dashboards/labels'
import { FIGURE_HEADS, SHOW_CHART, SHOW_FIGURES, showingSeries } from '@/lib/dashboards/labels-chart-view'

vi.mock('recharts', async () => (await import('./recharts-stub')).RECHARTS_STUB)
vi.mock('../use-element-width', () => ({ useElementWidth: () => 600 }))

import { figuresOf } from '../chart-figures'
import { stackedSeries } from '../chart-folds'
import { chartSample, statSample } from '../components-page/sample-components'
import { SHOP, bound, feedState, points, sampleMessage } from '../components-page/sample-parts'
import { MEMBER, NOW, drawn, fixClock } from './tile-fixtures'

fixClock()

beforeEach(() => {
  // jsdom has no layout: the app's dropdown measures its trigger.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const CHART = 'Orders by day'

async function openMenu(label: string) {
  const region = await screen.findByRole('region', { name: label })
  fireEvent.keyDown(within(region).getByRole('button', { name: tileMenu(label) }), { key: 'Enter' })
  return { region, menu: await screen.findByRole('menu') }
}

describe('Show the figures', () => {
  it('is in every chart’s menu for anyone, and swaps the chart for its table and back', async () => {
    drawn(chartSample(NOW), MEMBER)
    const first = await openMenu(CHART)
    expect(within(first.menu).getAllByRole('menuitem').map((item) => item.textContent)).toEqual([SHOW_FIGURES])
    fireEvent.click(within(first.menu).getByRole('menuitem', { name: SHOW_FIGURES }))

    const region = await screen.findByRole('region', { name: CHART })
    expect(within(region).queryByRole('img')).toBeNull()
    expect(within(region).getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual([FIGURE_HEADS.point, 'This week'])
    expect(within(region).getAllByRole('row')).toHaveLength(1 + 7)

    const second = await openMenu(CHART)
    fireEvent.click(within(second.menu).getByRole('menuitem', { name: SHOW_CHART }))
    expect(await within(await screen.findByRole('region', { name: CHART })).findByRole('img')).toBeInTheDocument()
  })

  it('is never offered on a figure', async () => {
    drawn(statSample(NOW), MEMBER)
    const region = await screen.findByRole('region', { name: 'Orders this week' })
    expect(within(region).queryByRole('button')).toBeNull()
  })
})

describe('the figures, by kind', () => {
  const SALES = [{ label: 'Sales', points: [{ x: 'Tea', y: 30 }, { x: 'Coffee', y: 70 }, { x: 'Cups', y: 0 }] }]

  it('give a whole every part, its value and its share, never folded, those not drawn last with no share', () => {
    const figures = figuresOf('donut', SALES)
    expect(figures.columns.map((column) => column.label)).toEqual([FIGURE_HEADS.part, 'Sales', FIGURE_HEADS.share])
    expect(figures.rows).toEqual([{ x: 'Tea', y: 30, share: 0.3 }, { x: 'Coffee', y: 70, share: 0.7 }, { x: 'Cups', y: 0, share: null }])
  })

  it('give a funnel its stages, largest first, with the share of the first, those not drawn last', () => {
    expect(figuresOf('funnel', SALES).rows).toEqual([
      { x: 'Coffee', y: 70, share: 1 }, { x: 'Tea', y: 30, share: 30 / 70 }, { x: 'Cups', y: 0, share: null },
    ])
  })

  it('list a negative value in every part-of-a-whole kind, though the picture cannot draw it', () => {
    const signed = [{ label: 'Profit', points: [{ x: 'North', y: 40 }, { x: 'South', y: -15 }, { x: 'East', y: 10 }] }]
    for (const kind of ['parts', 'pie', 'donut', 'treemap', 'funnel'] as const) {
      const rows = figuresOf(kind, signed).rows
      expect(rows.map((row) => row.x)).toContain('South')
      expect(rows.find((row) => row.x === 'South')).toEqual({ x: 'South', y: -15, share: null })
    }
  })

  it('give a scatter each point’s series, name and two numbers, and a heatmap each cell', () => {
    const pairs = figuresOf('scatter', [{ label: 'Shops', points: [{ x: 12, y: 340, label: 'North' }] }])
    expect(pairs.columns.map((column) => column.label)).toEqual([FIGURE_HEADS.series, FIGURE_HEADS.name, FIGURE_HEADS.across, FIGURE_HEADS.up])
    expect(pairs.rows).toEqual([{ series: 'Shops', name: 'North', x: 12, y: 340 }])
    const cells = figuresOf('heatmap', [{ label: 'Orders', points: [{ x: 'Mon', group: '09:00', y: 4 }, { x: 'Tue', y: 1 }] }])
    expect(cells.rows).toEqual([{ group: '09:00', x: 'Mon', y: 4 }])
  })

  it('give a stack from one grouped series a column per group', () => {
    const grouped = [{ label: 'Tickets', points: [{ x: 'Mon', group: 'open', y: 2 }, { x: 'Mon', group: 'closed', y: 5 }] }]
    const figures = figuresOf('bar-stacked', grouped)
    expect(figures.columns.map((column) => column.label)).toEqual([FIGURE_HEADS.point, 'open', 'closed'])
    expect(figures.rows).toEqual([{ x: 'Mon', s0: 2, s1: 5 }])
  })

  it('give a stack of eight groups eight columns, unfolded, though the picture folds them', () => {
    const groups = Array.from({ length: 8 }, (_unused, at) => `Team ${at + 1}`)
    const grouped = [{ label: 'Tickets', points: groups.map((group, at) => ({ x: 'Mon', group, y: at + 1 })) }]
    expect(stackedSeries(grouped).length).toBeLessThan(groups.length)
    const figures = figuresOf('bar-stacked', grouped)
    expect(figures.columns.map((column) => column.label)).toEqual([FIGURE_HEADS.point, ...groups])
    expect(figures.rows).toEqual([Object.fromEntries([['x', 'Mon'], ...groups.map((_group, at) => [`s${at}`, at + 1])])])
  })

  it('give a pie, parts, donut or treemap every part with its true share, though the picture folds them', () => {
    const values = [40, 20, 12, 10, 8, 6, 4]
    const seven = [{ label: 'Sales', points: values.map((y, at) => ({ x: `Line ${at + 1}`, y })) }]
    const rows = values.map((y, at) => ({ x: `Line ${at + 1}`, y, share: y / 100 }))
    for (const kind of ['pie', 'parts', 'donut', 'treemap'] as const) expect(figuresOf(kind, seven).rows).toEqual(rows)
  })
})

describe('the series note on a dashboard, through the Chart’s implementation', () => {
  const LIVE = 'Requests a second'
  const hours = (label: string) => ({ label, points: points([4, 7, 5], 'Hour ') })
  const answered = (count: number) => ({ series: Array.from({ length: count }, (_unused, at) => hours(`Route ${at}`)) })
  const liveChart = (series: readonly unknown[]) => ({ id: 'live', component: 'Chart', label: LIVE, kind: 'line', series, feed: 'live' })
  const page = (series: readonly unknown[]) => sampleMessage('sample_live', ['live'], [liveChart(series)], {
    live: feedState(NOW, { status: 'ok', source: SHOP, data: answered(3) }),
    other: feedState(NOW, { status: 'ok', source: SHOP, data: answered(3) }),
  })
  const NOTE = /of \d+ (or more )?series$/

  async function noteUnderChartAndTable(series: readonly unknown[]) {
    drawn(page(series), MEMBER)
    const region = await screen.findByRole('region', { name: LIVE })
    await within(region).findByRole('img')
    const underChart = within(region).queryByText(NOTE)?.textContent ?? null
    const { menu } = await openMenu(LIVE)
    fireEvent.click(within(menu).getByRole('menuitem', { name: SHOW_FIGURES }))
    const table = await screen.findByRole('region', { name: LIVE })
    await within(table).findAllByRole('columnheader')
    return [underChart, within(table).queryByText(NOTE)?.textContent ?? null]
  }

  it('says how many of the feed’s series it draws when every series is on the tile’s own feed', async () => {
    const own = [{ label: 'GET', points: bound('live', 'series/0/points') }]
    expect(await noteUnderChartAndTable(own)).toEqual([showingSeries(1, 3, false), showingSeries(1, 3, false)])
  })

  it('says nothing when one series is from another feed', async () => {
    const mixed = [{ label: 'GET', points: bound('live', 'series/0/points') }, { label: 'POST', points: bound('other', 'series/0/points') }]
    expect(await noteUnderChartAndTable(mixed)).toEqual([null, null])
  })

  it('says nothing when one series is written into the page', async () => {
    const written = [{ label: 'GET', points: bound('live', 'series/0/points') }, hours('Target')]
    expect(await noteUnderChartAndTable(written)).toEqual([null, null])
  })
})
