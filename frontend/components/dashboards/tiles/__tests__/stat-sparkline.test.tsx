/**
 * PRD-300, more chart kinds (14 Dec 2026) — a `Stat`'s trend line: a small line in the quiet ink under the figure, its
 * last point a dot in `chart-1` with a card ring, a text alternative with its span and where it went, nothing with
 * fewer than two points, and nothing more on a Stat without a trend. The chart library is stood in for and the tile
 * is measured at a fixed width.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { TREND_POINTS_MAX } from '@/lib/a2ui/limits'
import { trendAlt } from '@/lib/dashboards/labels-chart-view'

vi.mock('recharts', async () => (await import('./recharts-stub')).RECHARTS_STUB)
vi.mock('../use-element-width', () => ({ useElementWidth: () => 320 }))

import { SPARKLINE_HEIGHT, StatSparkline, trendPointsOf } from '../stat-sparkline'
import { StatView } from '../stat-view'

const TREND = [120, 140, 130, 186].map((y, at) => ({ x: `Week ${at + 1}`, y }))

afterEach(cleanup)

describe('a figure’s trend line', () => {
  it('draws a line in the quiet ink, its last point a chart-1 dot ringed in the card, and says where it went', () => {
    render(<StatSparkline trend={TREND} />)
    expect(screen.getByRole('img', { name: trendAlt('Week 1', 'Week 4', '120', '186') })).toBeInTheDocument()
    expect(screen.getByTestId('LineChart').getAttribute('data-height')).toBe(String(SPARKLINE_HEIGHT))
    expect(screen.getByTestId('Line').getAttribute('data-stroke')).toBe('hsl(var(--muted-foreground))')
    const dot = screen.getByTestId('ReferenceDot')
    expect([dot.getAttribute('data-x'), dot.getAttribute('data-y')]).toEqual(['Week 4', '186'])
    expect(dot.getAttribute('data-fill')).toBe('hsl(var(--chart-1))')
    expect(dot.getAttribute('data-stroke')).toBe('hsl(var(--card))')
  })

  it('draws no line with fewer than two points, or with points that are not points, its box kept hidden', () => {
    const { container } = render(<StatSparkline trend={TREND.slice(0, 1)} />)
    render(<StatSparkline trend={{ '@path': '/feeds/visits/data/trend' }} />)
    expect(screen.queryByRole('img')).toBeNull()
    expect(screen.queryByTestId('LineChart')).toBeNull()
    expect((container.querySelector('[data-stat-trend]') as HTMLElement).hidden).toBe(true)
  })

  it('keeps the newest 31 points', () => {
    const long = Array.from({ length: 40 }, (_unused, at) => ({ x: at, y: at }))
    expect(trendPointsOf(long)).toHaveLength(TREND_POINTS_MAX)
    expect(trendPointsOf(long)[0]).toEqual({ x: 9, y: 9 })
  })
})

describe('a Stat', () => {
  it('draws its trend under the figure, and nothing more without one or while it shows no figures', () => {
    render(<StatView value={186} trend={TREND} showsFigures />)
    expect(screen.getByText('186')).toBeInTheDocument()
    expect(screen.getByRole('img')).toBeInTheDocument()
    cleanup()
    render(<StatView value={186} showsFigures />)
    render(<StatView value={186} trend={TREND} showsFigures={false} />)
    expect(screen.queryByRole('img')).toBeNull()
  })
})
