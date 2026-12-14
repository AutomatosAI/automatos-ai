/**
 * PRD-300, more chart kinds (14 Dec 2026) — a page's `Stat` hands its `trend` to the figure's view, written into the
 * page or bound to its feed's `/data/trend` and resolved as `value` is, so the line under the figure draws; a
 * `Progress` with `ring: true` hands it on, so its share is drawn as a ring, and one without it keeps the bar. Drawn
 * through the dashboards' real surface; the chart library is the renderers' stand-in.
 */
import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { formatValue } from '@/lib/dashboards/format'
import { trendAlt } from '@/lib/dashboards/labels-chart-view'
import type { PageMessage } from '@/lib/dashboards/types'

import { SHOP, bound, feedState, points, progress, sampleMessage, stat } from '@/components/dashboards/tiles/components-page/sample-parts'
import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { MANAGER, NOW, fixClock } from '@/components/dashboards/tiles/__tests__/tile-fixtures'

vi.mock('recharts', async () => (await import('@/components/dashboards/tiles/__tests__/recharts-stub')).RECHARTS_STUB)
vi.mock('next/dynamic', async () => {
  const live = await import('@/components/dashboards/tiles/live-surface')
  return { default: () => live.LiveSurface }
})

fixClock()

beforeEach(() => {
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

const BOUND = 'Visits, bound'
const WRITTEN = 'Visits, written'
const NONE = 'Visits, no trend'
const RING = 'Sign-ups, ring'
const BAR = 'Sign-ups, bar'
const TREND = points([820, 910, 1010, 1240], 'Week ')

function page(): PageMessage {
  const ok = (data: Record<string, unknown>) => feedState(NOW, { status: 'ok', source: SHOP, data })
  return sampleMessage('sample_trend_ring', ['bound', 'written', 'none', 'ring', 'bar'], [
    { ...stat('bound', BOUND, 'bound', { withChange: false }), trend: bound('bound', 'trend') },
    { ...stat('written', WRITTEN, 'written', { withChange: false }), trend: TREND },
    stat('none', NONE, 'none', { withChange: false }),
    { ...progress('ring', RING, 'ring', 500), ring: true },
    progress('bar', BAR, 'bar', 500),
  ], {
    bound: ok({ value: 1240, trend: TREND }),
    written: ok({ value: 1240 }),
    none: ok({ value: 1240 }),
    ring: ok({ value: 320 }),
    bar: ok({ value: 320 }),
  })
}

const TREND_ALT = trendAlt('Week 1', 'Week 4', formatValue(820), formatValue(1240))

describe("a Stat's trend", () => {
  it.each([BOUND, WRITTEN])('%s reaches the figure, which draws its line', async (label) => {
    render(<DashboardSurface messages={[page()]} tile={MANAGER} />)
    const tile = await screen.findByRole('region', { name: label })
    expect(within(tile).getByRole('img', { name: TREND_ALT })).toHaveAttribute('data-stat-trend')
  })

  it('draws no line for a figure without one', async () => {
    render(<DashboardSurface messages={[page()]} tile={MANAGER} />)
    const tile = await screen.findByRole('region', { name: NONE })
    expect(tile.querySelector('[data-stat-trend]')).toBeNull()
  })
})

describe("a Progress's ring", () => {
  it('reaches the target, which draws its share as a ring; without it, the bar', async () => {
    render(<DashboardSurface messages={[page()]} tile={MANAGER} />)
    const ring = await screen.findByRole('region', { name: RING })
    expect(ring.querySelector('[data-progress-ring]')).not.toBeNull()
    expect(within(ring).getByRole('progressbar')).toBeInTheDocument()
    const bar = await screen.findByRole('region', { name: BAR })
    expect(bar.querySelector('[data-progress-ring]')).toBeNull()
    expect(within(bar).getByRole('progressbar')).toBeInTheDocument()
  })
})
