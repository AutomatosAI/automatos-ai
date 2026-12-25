/**
 * PRD-300, more chart kinds (14 Dec 2026) — every kind draws its marks; bars with a line keep ONE y axis; a legend for
 * two or more series and none for one; a text alternative for every kind; the screen reader's table of every value,
 * cut at a hundred rows; the sentence a chart says when its figures cannot be drawn as its kind; and the height rule,
 * every kind's box at least the chart height. The chart library is stood in for (./recharts-stub.tsx) and the tile
 * is measured at a fixed width, as ./colour-each-bar.test.tsx does. Telemetry follow-up (15 Dec 2026): the note that a
 * chart draws fewer of its feed's series than the query answered stands under the chart and under its table of figures,
 * and only when the chart is told every series is on the tile's own feed.
 */
import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { CHART_KINDS, type ChartKind } from '@/lib/a2ui/limits'
import { CHART_KIND_ALT, showing } from '@/lib/dashboards/labels'
import {
  HEATMAP_NEEDS_CELLS,
  HEATMAP_SCROLLS,
  NEEDS_TWO_SERIES,
  NO_WHOLE,
  RADAR_NEEDS_THREE,
  SCATTER_NEEDS_PAIRS,
  andMore,
  ofCategories,
  ofCells,
  ofPoints,
  ofSeries,
  otherParts,
  showingColumns,
  showingSeries,
} from '@/lib/dashboards/labels-chart-view'

const size = vi.hoisted(() => ({ width: 600 as number | null }))

vi.mock('recharts', async () => (await import('./recharts-stub')).RECHARTS_STUB)
vi.mock('../use-element-width', () => ({ useElementWidth: () => size.width }))

import { endLabel } from '../chart-cartesian'
import { CHART_HEIGHT, COMPACT_MARGIN_RIGHT, END_LABEL_MAX_RIGHT, MARGIN } from '../chart-marks'
import { ChartView } from '../chart-view'
import { FiguresProvider } from '../tile-figures'

const LABEL = 'Orders'
const week = (label: string, from = 1) => ({ label, points: ['Mon', 'Tue', 'Wed', 'Thu'].map((x, at) => ({ x, y: from + at })) })
const SEVEN = [{ label: 'Sales', points: ['A', 'B', 'C', 'D', 'E', 'F', 'G'].map((x, at) => ({ x, y: [10, 50, 5, 20, 15, 1, 30][at] })) }]
const GROUPED = [{ label: 'Tickets', points: ['Mon', 'Tue'].flatMap((x) => ['open', 'closed'].map((group, at) => ({ x, group, y: at + 2 }))) }]
const PAIRS = [{ label: 'Shops', points: [{ x: 12, y: 340, label: 'North' }, { x: 3, y: 90, label: 'South' }, { x: 'n/a', y: 1 }] }]
const CELLS = [{ label: 'Orders', points: ['Mon', 'Tue', 'Wed'].flatMap((x) => ['09:00', '10:00'].map((group, at) => ({ x, group, y: at * 10 }))) }]

/** A series each kind can draw. */
const DRAWABLE: Readonly<Record<ChartKind, unknown>> = {
  bar: [week('This week')],
  line: [week('This week')],
  area: [week('This week')],
  parts: SEVEN,
  'bar-horizontal': [week('This week')],
  'bar-stacked': [week('Open'), week('Closed')],
  'bar-line': [week('Orders'), week('Target', 3)],
  'area-stacked': GROUPED,
  pie: SEVEN,
  donut: SEVEN,
  treemap: SEVEN,
  funnel: SEVEN,
  radar: [week('This week')],
  scatter: PAIRS,
  heatmap: CELLS,
}

function drawn(kind: ChartKind, series: unknown = DRAWABLE[kind]) {
  return render(<ChartView label={LABEL} kind={kind} series={series} showsFigures />)
}

function altOf(): string {
  return screen.getByRole('img').getAttribute('aria-label') ?? ''
}

beforeEach(() => {
  size.width = 600
})

afterEach(cleanup)

describe('every kind', () => {
  it.each(CHART_KINDS)('%s keeps a box at least the chart height, and names the tile in its text alternative', (kind) => {
    const { container } = drawn(kind)
    const box = container.querySelector(`[data-chart-box="${kind}"]`) as HTMLElement
    expect(box.style.minHeight).toBe(`${CHART_HEIGHT}px`)
    expect(altOf().startsWith(LABEL)).toBe(true)
    expect(altOf()).toContain(CHART_KIND_ALT[kind])
  })

  it.each(CHART_KINDS)('%s draws an empty box of the chart height with the same alternative when it has no figures', (kind) => {
    const { container } = render(<ChartView label={LABEL} kind={kind} series={DRAWABLE[kind]} showsFigures={false} />)
    const box = container.querySelector(`[data-chart-box="${kind}"]`) as HTMLElement
    expect(box.style.minHeight).toBe(`${CHART_HEIGHT}px`)
    expect(altOf()).toBe(`${LABEL}: ${CHART_KIND_ALT[kind]}`)
    expect(screen.queryByRole('table', { hidden: true })).toBeNull()
  })
})

describe('the kinds on two axes', () => {
  it('stack bars in the card-coloured gap, rounding only the top segment', () => {
    drawn('bar-stacked')
    const bars = screen.getAllByTestId('Bar')
    expect(bars.map((bar) => bar.getAttribute('data-stackid'))).toEqual(['stack', 'stack'])
    expect(bars.map((bar) => bar.getAttribute('data-radius'))).toEqual(['0,0,0,0', '2,2,0,0'])
    expect(bars.map((bar) => bar.getAttribute('data-stroke'))).toEqual(['hsl(var(--card))', 'hsl(var(--card))'])
    expect(altOf()).toBe(`${LABEL}, Mon to Thu: ${ofSeries(CHART_KIND_ALT['bar-stacked'], 2)}`)
  })

  it('stack areas from one grouped series, one area per group, each named in the legend', () => {
    drawn('area-stacked')
    expect(screen.getAllByTestId('Area').map((area) => area.getAttribute('data-name'))).toEqual(['open', 'closed'])
    const legend = screen.getByRole('list')
    expect(within(legend).getByText('open')).toBeInTheDocument()
    expect(within(legend).getByText('closed')).toBeInTheDocument()
  })

  it('draw bars with a line on ONE y axis, the last series the line', () => {
    drawn('bar-line', [week('Orders'), week('Last week', 2), week('Target', 3)])
    expect(screen.getAllByTestId('YAxis')).toHaveLength(1)
    expect(screen.getAllByTestId('Bar').map((bar) => bar.getAttribute('data-name'))).toEqual(['Orders', 'Last week'])
    expect(screen.getAllByTestId('Line').map((line) => line.getAttribute('data-name'))).toEqual(['Target'])
  })

  it('turn bars across, at most twelve categories, and say how many there were', () => {
    const fifteen = [{ label: 'Sold', points: Array.from({ length: 15 }, (_unused, at) => ({ x: `Item ${at}`, y: at })) }]
    drawn('bar-horizontal', fifteen)
    const chart = screen.getByTestId('ComposedChart')
    expect(chart.getAttribute('data-layout')).toBe('vertical')
    expect(chart.getAttribute('data-count')).toBe('12')
    expect(Number(chart.getAttribute('data-height'))).toBeGreaterThan(CHART_HEIGHT)
    expect(screen.getByText(showing(12, 15))).toBeInTheDocument()
  })

  it('keep the existing bar, line and area marks: 46 px bars, 2 px ends, a 16 % wash', () => {
    drawn('bar')
    expect(screen.getByTestId('Bar').getAttribute('data-maxbarsize')).toBe('46')
    expect(screen.getByTestId('Bar').getAttribute('data-radius')).toBe('2,2,0,0')
    cleanup()
    drawn('area')
    expect(screen.getByTestId('Area').getAttribute('data-fillopacity')).toBe('0.16')
  })

  it.each(['bar', 'bar-stacked', 'bar-horizontal'] as const)('%s uses compact right margin without end labels', (kind) => {
    drawn(kind)
    expect(screen.getByTestId('ComposedChart').getAttribute('data-margin-right')).toBe(String(COMPACT_MARGIN_RIGHT))
  })

  it('expands line chart right margin for longer series names and caps at END_LABEL_MAX_RIGHT', () => {
    drawn('line', [week('Production API')])
    expect(screen.getByTestId('ComposedChart').getAttribute('data-margin-right')).toBe('106')
    cleanup()
    drawn('line', [week('Very Long Background Workers Queue')])
    expect(screen.getByTestId('ComposedChart').getAttribute('data-margin-right')).toBe(String(END_LABEL_MAX_RIGHT))
  })

  it('sizes bar-line right margin from the end-labeled line series rather than bar series', () => {
    drawn('bar-line', [week('Very Long Bar Series Name'), week('Target', 3)])
    expect(screen.getByTestId('ComposedChart').getAttribute('data-margin-right')).toBe(String(MARGIN.right))
  })

  it('caps right margin to tile share on narrow tiles and never shrinks below compact margin', () => {
    size.width = 240
    drawn('line', [week('Very Long Background Workers Queue')])
    expect(screen.getByTestId('ComposedChart').getAttribute('data-margin-right')).toBe('67')
    cleanup()
    size.width = 30
    drawn('line', [week('A')])
    expect(screen.getByTestId('ComposedChart').getAttribute('data-margin-right')).toBe(String(COMPACT_MARGIN_RIGHT))
  })

  it('keeps at least default right margin for empty or single-character line series on standard tiles', () => {
    drawn('line', [week('')])
    expect(screen.getByTestId('ComposedChart').getAttribute('data-margin-right')).toBe(String(MARGIN.right))
    cleanup()
    drawn('line', [week('X')])
    expect(screen.getByTestId('ComposedChart').getAttribute('data-margin-right')).toBe(String(MARGIN.right))
  })

  it('truncates overflowing end labels with an ellipsis and preserves full name in SVG title', () => {
    const RenderLabel = endLabel('Background Jobs', 3, 77)
    const { container } = render(<svg>{RenderLabel({ x: 100, y: 40, index: 3 })}</svg>)
    const text = container.querySelector('text') as SVGTextElement
    expect(text.querySelector('title')?.textContent).toBe('Background Jobs')
    expect(text.childNodes[1]?.textContent).toBe('Background…')
  })

  it('keeps at least one character before ellipsis on very narrow label budgets', () => {
    const RenderLabel = endLabel('Latency', 0, 4)
    const { container } = render(<svg>{RenderLabel({ x: 50, y: 20, index: 0 })}</svg>)
    const text = container.querySelector('text') as SVGTextElement
    expect(text.querySelector('title')?.textContent).toBe('Latency')
    expect(text.childNodes[1]?.textContent).toBe('L…')
  })
})

describe('legends', () => {
  it('name two or more series, and none for one series or for a whole', () => {
    drawn('bar-stacked')
    expect(screen.getByRole('list')).toBeInTheDocument()
    cleanup()
    drawn('bar')
    expect(screen.queryByRole('list')).toBeNull()
    cleanup()
    drawn('radar', [week('This week'), week('Last week', 2)])
    expect(within(screen.getByRole('list')).getByText('Last week')).toBeInTheDocument()
  })
})

describe('the wholes', () => {
  it('draw a pie and a donut of four parts and Other, with their list', () => {
    const { container } = drawn('pie')
    expect(screen.getByTestId('Pie').getAttribute('data-innerradius')).toBe('0')
    expect(screen.getAllByTestId('Cell')).toHaveLength(5)
    expect(container.textContent).toContain(otherParts(3))
    cleanup()
    drawn('donut')
    expect(Number(screen.getByTestId('Pie').getAttribute('data-innerradius'))).toBeGreaterThan(0)
  })

  it('draw a treemap of every part when there are twelve or fewer', () => {
    drawn('treemap')
    expect(screen.getByTestId('Treemap').getAttribute('data-count')).toBe('7')
  })

  it('draw the list beside a pie before the tile is measured', () => {
    size.width = null
    drawn('pie')
    expect(screen.queryByTestId('PieChart')).toBeNull()
    expect(screen.getByText(otherParts(3))).toBeInTheDocument()
  })
})

describe('radar and scatter', () => {
  it('draw a radar of each series over its categories', () => {
    drawn('radar', [week('This week'), week('Last week', 2)])
    expect(screen.getAllByTestId('Radar')).toHaveLength(2)
    expect(altOf()).toBe(`${LABEL}: ${ofCategories(CHART_KIND_ALT.radar, 4)}`)
  })

  it('plot only the pairs of numbers, and say when the feed held more points than it gave', () => {
    drawn('scatter')
    expect(screen.getByTestId('Scatter').getAttribute('data-count')).toBe('2')
    expect(altOf()).toBe(`${LABEL}: ${ofPoints(CHART_KIND_ALT.scatter, 2)}`)
  })
})

describe('the heatmap', () => {
  it('says its rows, columns, least and most', () => {
    drawn('heatmap')
    expect(altOf()).toBe(`${LABEL}: ${ofCells(CHART_KIND_ALT.heatmap, 2, 3, '0', '10')}`)
  })

  it('keeps the newest date columns on a narrow tile, and says how many', () => {
    size.width = 120
    const october = Array.from({ length: 31 }, (_unused, at) => ({ x: `2026-10-${String(at + 1).padStart(2, '0')}`, group: 'All', y: at }))
    drawn('heatmap', [{ label: 'Orders', points: october }])
    expect(screen.getByText(showingColumns(5, 31))).toBeInTheDocument()
  })

  it('keeps every hour on a narrow tile, scrolling sideways, and never says it shows fewer', () => {
    size.width = 120
    const hours = Array.from({ length: 24 }, (_unused, at) => ({ x: `${String(at).padStart(2, '0')}:00`, group: 'All', y: at }))
    drawn('heatmap', [{ label: 'Orders', points: hours }])
    expect(screen.getByRole('group', { name: HEATMAP_SCROLLS })).toBeInTheDocument()
    expect(screen.queryByText(/^Showing /)).toBeNull()
  })
})

describe("a live feed's warn and critical levels", () => {
  const levelsOf = (kind: ChartKind, series: unknown = DRAWABLE[kind]) => {
    render(<ChartView label={LABEL} kind={kind} series={series} thresholds={{ warn: 3, critical: 8 }} showsFigures />)
    return screen.queryAllByTestId('ReferenceLine').map((line) => [line.dataset.x, line.dataset.y])
  }

  it.each(['bar', 'line', 'area', 'bar-line'] as const)('%s draws each level across its value axis', (kind) => {
    expect(levelsOf(kind)).toEqual([[undefined, '3'], [undefined, '8']])
  })

  it('bars across draw them upright, as their values run along', () => {
    expect(levelsOf('bar-horizontal')).toEqual([['3', undefined], ['8', undefined]])
  })

  it.each(['bar-stacked', 'area-stacked'] as const)('%s of several series draws none: its height is their total', (kind) => {
    expect(levelsOf(kind)).toEqual([])
  })
})

describe('figures that cannot be drawn as the kind', () => {
  it.each([
    ['bar-line', [week('Orders')], NEEDS_TWO_SERIES],
    ['bar-stacked', [week('Orders')], NEEDS_TWO_SERIES],
    ['radar', [{ label: 'Score', points: [{ x: 'Speed', y: 3 }, { x: 'Care', y: 4 }] }], RADAR_NEEDS_THREE],
    ['scatter', [{ label: 'Shops', points: [{ x: 'North', y: 3 }] }], SCATTER_NEEDS_PAIRS],
    ['heatmap', [week('Orders')], HEATMAP_NEEDS_CELLS],
    ['pie', [{ label: 'Sales', points: [{ x: 'A', y: 0 }] }], NO_WHOLE],
  ] as const)('%s says why in its box, at the chart height', (kind, series, sentence) => {
    const { container } = drawn(kind, series)
    expect(screen.getByText(sentence)).toBeInTheDocument()
    expect((container.querySelector(`[data-chart-box="${kind}"]`) as HTMLElement).style.minHeight).toBe(`${CHART_HEIGHT}px`)
    expect(screen.queryByRole('img')).toBeNull()
  })
})

describe('the screen reader’s table', () => {
  it('holds every value of the chart, a column per series', () => {
    drawn('bar-line')
    const table = screen.getByRole('table', { name: LABEL })
    expect(within(table).getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual(['Point', 'Orders', 'Target'])
    expect(within(table).getAllByRole('row')).toHaveLength(1 + 4)
  })

  it('holds every part of a whole, never folded, each with its share of the whole', () => {
    drawn('pie')
    const table = screen.getByRole('table', { name: LABEL })
    expect(within(table).getAllByRole('row')).toHaveLength(1 + 7)
    expect(within(table).getByText('38%')).toBeInTheDocument()
  })

  it('stops at a hundred rows and says how many more', () => {
    const many = [{ label: 'Sold', points: Array.from({ length: 130 }, (_unused, at) => ({ x: at, y: at })) }]
    drawn('line', many)
    const table = screen.getByRole('table', { name: LABEL })
    expect(within(table).getAllByRole('row')).toHaveLength(1 + 100 + 1)
    expect(within(table).getByText(andMore(30))).toBeInTheDocument()
  })
})

describe('the table “Show the figures” draws', () => {
  it('lists every figure in the table, past the fifty rows a Table shows, so the latest can be read', () => {
    const long = [{ label: 'Orders', points: Array.from({ length: 120 }, (_unused, at) => ({ x: `Point ${at + 1}`, y: at })) }]
    render(
      <FiguresProvider value={{ asTable: true, data: undefined, offer: () => undefined }}>
        <ChartView label={LABEL} kind="line" series={long} showsFigures />
      </FiguresProvider>,
    )
    const table = screen.getByRole('group', { name: LABEL })
    expect(within(table).getAllByRole('row')).toHaveLength(1 + 120)
    expect(within(table).getByRole('cell', { name: 'Point 120' })).toBeInTheDocument()
    expect(within(table).getByText(showing(120, 120))).toBeInTheDocument()
  })
})

describe('a chart that draws fewer of a telemetry feed’s series than its query answered', () => {
  const ANSWERED = { series: [week('GET'), week('POST'), week('PUT')] }
  const withFeed = (asTable: boolean, seriesOnOwnFeed?: boolean) => {
    const value = { asTable, data: ANSWERED, offer: () => undefined }
    return render(
      <FiguresProvider value={value}>
        <ChartView label={LABEL} kind="line" series={[week('GET')]} showsFigures seriesOnOwnFeed={seriesOnOwnFeed} />
      </FiguresProvider>,
    )
  }

  it('says so under the chart when every series is on the tile’s own feed', () => {
    withFeed(false, true)
    expect(screen.getByRole('img')).toBeInTheDocument()
    expect(screen.getByText(showingSeries(1, 3, false))).toBeInTheDocument()
  })

  it('says so under its table of figures too, which holds the drawn series only', () => {
    withFeed(true, true)
    expect(screen.queryByRole('img')).toBeNull()
    const heads = screen.getAllByRole('columnheader').map((cell) => cell.textContent)
    expect(heads).toEqual(['Point', 'GET'])
    expect(screen.getByText(showingSeries(1, 3, false))).toBeInTheDocument()
  })

  it.each([false, undefined])('says nothing, under the chart or the table, when on its own feed is %s', (own) => {
    withFeed(false, own)
    expect(screen.queryByText(/ series$/)).toBeNull()
    cleanup()
    withFeed(true, own)
    expect(screen.queryByText(/ series$/)).toBeNull()
  })
})
