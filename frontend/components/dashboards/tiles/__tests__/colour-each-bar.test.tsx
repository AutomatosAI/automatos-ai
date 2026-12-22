/**
 * PRD-300 (12 Dec) — a bar chart's "colour each bar": the catalogue's `Chart` takes an optional boolean
 * `colourEachBar`, and the chart draws each bar of a bar chart of one series in the next of the theme's chart
 * colours (the colours the parts of a whole take). Off, on another kind, or with two series, every bar of a series
 * keeps the series' colour. Past five bars it draws one colour, never a cycled one (14 Dec 2026, ruling 6). The chart
 * library is stood in for, so each bar's fill is read as the chart hands it over.
 */
import { cleanup, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('recharts', () => {
  const Pass = ({ children }: { children?: ReactNode }) => <div>{children}</div>
  const Nothing = () => null
  return {
    ComposedChart: Pass,
    CartesianGrid: Nothing,
    XAxis: Nothing,
    YAxis: Nothing,
    LabelList: Nothing,
    Tooltip: Nothing,
    Line: Pass,
    Area: Pass,
    Bar: ({ children, fill }: { children?: ReactNode; fill?: string }) => <div data-testid="bar" data-fill={fill}>{children}</div>,
    Cell: ({ fill }: { fill?: string }) => <span data-testid="cell" data-fill={fill} />,
  }
})

import { ChartApi } from '@/lib/a2ui/apis'

import { CartesianChart } from '../chart-cartesian'
import { SERIES_COLOURS } from '../chart-colours'
import type { ChartSeries } from '../chart-data'

const WIDTH = 600
const ONE: readonly ChartSeries[] = [{ label: 'Tasks', points: [{ x: 'Open', y: 4 }, { x: 'Doing', y: 2 }, { x: 'Done', y: 9 }] }]
const TWO: readonly ChartSeries[] = [...ONE, { label: 'Last week', points: ONE[0].points }]
const CHART = { label: 'Tasks by status', kind: 'bar', series: [{ label: 'Tasks', points: [] }] }

afterEach(cleanup)

function cellFills(): readonly (string | null)[] {
  return screen.queryAllByTestId('cell').map((cell) => cell.getAttribute('data-fill'))
}

describe('the catalogue', () => {
  it('takes colourEachBar on a chart as a plain boolean, and draws as before without it', () => {
    expect(ChartApi.schema.safeParse({ ...CHART, colourEachBar: true }).success).toBe(true)
    expect(ChartApi.schema.safeParse({ ...CHART, colourEachBar: false }).success).toBe(true)
    expect(ChartApi.schema.safeParse(CHART).success).toBe(true)
    expect(ChartApi.schema.safeParse({ ...CHART, colourEachBar: 'yes' }).success).toBe(false)
    expect(ChartApi.schema.safeParse({ ...CHART, colourEachBar: { '@path': '/colour' } }).success).toBe(false)
  })
})

describe('the bars', () => {
  it('colour each bar of one series in the theme chart colours, in order, when on', () => {
    render(<CartesianChart kind="bar" series={ONE} width={WIDTH} colourEachBar />)
    expect(cellFills()).toEqual(SERIES_COLOURS.slice(0, 3))
  })

  it('keep the series colour when off or left out', () => {
    render(<CartesianChart kind="bar" series={ONE} width={WIDTH} />)
    render(<CartesianChart kind="bar" series={ONE} width={WIDTH} colourEachBar={false} />)
    expect(cellFills()).toEqual([])
    expect(screen.getAllByTestId('bar').map((bar) => bar.getAttribute('data-fill'))).toEqual([SERIES_COLOURS[0], SERIES_COLOURS[0]])
  })

  it('draw one colour past five bars, never starting the colours again', () => {
    const six: readonly ChartSeries[] = [{ label: 'Tasks', points: ['a', 'b', 'c', 'd', 'e', 'f'].map((x, y) => ({ x, y })) }]
    render(<CartesianChart kind="bar" series={six} width={WIDTH} colourEachBar />)
    expect(cellFills()).toEqual([])
    expect(screen.getByTestId('bar').getAttribute('data-fill')).toBe(SERIES_COLOURS[0])
  })

  it('ignore it with two series, and on a line', () => {
    render(<CartesianChart kind="bar" series={TWO} width={WIDTH} colourEachBar />)
    render(<CartesianChart kind="line" series={ONE} width={WIDTH} colourEachBar />)
    expect(cellFills()).toEqual([])
  })
})
