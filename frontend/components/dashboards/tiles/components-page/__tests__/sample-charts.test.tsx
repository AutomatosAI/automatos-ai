/**
 * PRD-300, more chart kinds — the components page shows every new chart kind with made-up figures, each a part the
 * catalogue takes, laid out by width; a figure's trend line and a target drawn as a ring; a pie and a heatmap in
 * states 1 to 6; and the figures a chart cannot draw. It still calls no route. The chart library is the renderers'
 * stand-in (../../__tests__/recharts-stub.tsx).
 */
import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ChartApi, ProgressApi, StatApi } from '@/lib/a2ui/apis'
import { CHART_KINDS } from '@/lib/a2ui/limits'
import { componentOf } from '@/lib/dashboards/document'
import { STATE_TITLES } from '@/lib/dashboards/labels'
import { CHART_KINDS_CAPTION, CHART_STATES_CAPTION, CHART_UNFIT_CAPTION } from '@/lib/dashboards/labels-charts'
import type { PageComponent, PageMessage } from '@/lib/dashboards/types'

import { fixClock } from '../../__tests__/tile-fixtures'
import { DashboardComponents } from '../dashboard-components'
import { chartKindsSample, chartStatesSample, chartUnfitSample } from '../sample-charts'
import { statSample } from '../sample-components'
import { progressSample } from '../sample-groups'

vi.mock('recharts', async () => (await import('../../__tests__/recharts-stub')).RECHARTS_STUB)
vi.mock('next/dynamic', async () => {
  const live = await import('../../live-surface')
  return { default: () => live.LiveSurface }
})
vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title }: { title: string }) => <h1>{title}</h1>,
}))

fixClock()

const NOW = new Date('2026-12-14T10:00:00Z')
const NEW_KINDS = CHART_KINDS.slice(4)
const STATES_SHOWN = 6
const fetchSpy = vi.fn()

const chartsOf = (message: PageMessage): readonly PageComponent[] =>
  message.createSurface.components.filter((component) => component.component === 'Chart')

/** A part without the page's own keys, as the catalogue's schema reads it. */
function propertiesOf(component: PageComponent): Record<string, unknown> {
  const { id: _id, component: _name, ...properties } = component
  return properties
}

beforeEach(() => {
  vi.stubGlobal('fetch', fetchSpy)
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  fetchSpy.mockClear()
})

describe('the samples of the chart kinds', () => {
  it('hold every new kind, each a chart the catalogue takes, laid out by width', () => {
    const charts = chartsOf(chartKindsSample(NOW))
    expect(new Set(charts.map((component) => component.kind))).toEqual(new Set(NEW_KINDS))
    for (const component of charts) {
      expect(ChartApi.schema.safeParse(propertiesOf(component)).success).toBe(true)
      expect(component.width).toBeDefined()
    }
  })

  it('give the scatter more shoppers than it draws, and the heatmap twelve rows over 31 days', () => {
    const feeds = chartKindsSample(NOW).createSurface.dataModel?.feeds as Record<string, { data: { points: unknown[]; total?: number } }>
    expect(feeds.scatter.data.points).toHaveLength(500)
    expect(feeds.scatter.data.total).toBeGreaterThan(500)
    expect(feeds.heatmap.data.points).toHaveLength(12 * 31)
  })

  it('show a figure with its trend line and a target drawn as a ring', () => {
    const visits = componentOf(statSample(NOW), 'visits')!
    expect(visits.trend).toEqual({ '@path': '/feeds/visits/data/trend' })
    expect(StatApi.schema.safeParse(propertiesOf(visits)).success).toBe(true)
    const ring = componentOf(progressSample(NOW), 'signups')!
    expect(ring.ring).toBe(true)
    expect(ProgressApi.schema.safeParse(propertiesOf(ring)).success).toBe(true)
  })

  it('draw a pie and a heatmap in states 1 to 6, and two charts that cannot be drawn', () => {
    const states = chartStatesSample(NOW, 'states')
    expect(chartsOf(states).map((component) => component.kind)).toEqual(
      Array.from({ length: STATES_SHOWN }, () => ['pie', 'heatmap']).flat(),
    )
    const lines = states.createSurface.components.filter((component) => component.component === 'Text').map((component) => component.text)
    expect(lines).toEqual(STATE_TITLES.slice(0, STATES_SHOWN))
    expect(chartsOf(chartUnfitSample(NOW)).map((component) => component.kind)).toEqual(['radar', 'scatter'])
  })
})

describe('the components page', () => {
  it('draws the chart kinds, their states and the charts that cannot be drawn, and calls no route', async () => {
    render(<DashboardComponents />)
    expect(screen.getByText(CHART_KINDS_CAPTION)).toBeInTheDocument()
    expect(screen.getByText(CHART_STATES_CAPTION)).toBeInTheDocument()
    expect(screen.getByText(CHART_UNFIT_CAPTION)).toBeInTheDocument()
    expect(await screen.findByRole('region', { name: 'Visits against spend, by shop' })).toBeInTheDocument()
    expect(await screen.findByRole('region', { name: 'Sign-ups this month' })).toBeInTheDocument()
    await waitFor(() => expect(screen.getAllByRole('region', { name: 'Where orders come from' })).toHaveLength(1 + STATES_SHOWN))
    expect(screen.getAllByRole('region', { name: 'Orders by hour, this month' })).toHaveLength(1 + STATES_SHOWN)
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it('draws the figure with its trend line and the target drawn as a ring', async () => {
    render(<DashboardComponents />)
    const visits = await screen.findByRole('region', { name: 'Shop visits this week' })
    expect(within(visits).getByRole('img', { name: /^Trend, Week 1 to Week 12/ })).toHaveAttribute('data-stat-trend')
    const signups = await screen.findByRole('region', { name: 'Sign-ups this month' })
    expect(signups.querySelector('[data-progress-ring]')).not.toBeNull()
    expect(within(signups).getByRole('progressbar')).toBeInTheDocument()
  })
})
