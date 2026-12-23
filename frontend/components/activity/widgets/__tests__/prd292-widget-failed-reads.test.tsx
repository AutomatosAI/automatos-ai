/**
 * PRD-292 §4.7 (US-205, D7) — a Summary widget whose read failed shows a muted dash where its number was and one plain
 * line where its rows were: never a 0, an all-is-well empty state or a healthy colour. Loading keeps today's look.
 */
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

type Read = { data?: unknown; isLoading: boolean; isError: boolean }
const FAILED: Read = { data: undefined, isLoading: false, isError: true }
const LOADING: Read = { data: undefined, isLoading: true, isError: false }

const reads = vi.hoisted(() => ({
  feed: { data: undefined, isLoading: false, isError: true } as Read,
  board: { data: undefined, isLoading: false, isError: true } as Read,
  reports: { data: undefined, isLoading: false, isError: true } as Read,
  needs: { data: undefined, isLoading: false, isError: true } as Read,
  cost: { data: undefined, isLoading: false, isError: true } as Read,
  perf: { data: undefined, isLoading: false, isError: true } as Read,
  playbooks: { data: undefined, isLoading: false, isError: true } as Read,
}))

vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('next/link', () => ({
  default: ({ href, children, scroll: _scroll, ...rest }: { href: string; children?: ReactNode; scroll?: boolean }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  PieChart: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  AreaChart: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  Pie: () => null,
  Cell: () => null,
  Tooltip: () => null,
  Area: () => null,
  XAxis: () => null,
}))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ({ workspace: { id: 'ws-1' } }) }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [], isLoading: false }) }))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityFeed: () => reads.feed,
  useBoardStats: () => reads.board,
  useAgentReports: () => reads.reports,
}))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => reads.needs }))
vi.mock('@/hooks/use-kpi-api', () => ({
  useCostTracker: () => reads.cost,
  useAgentPerformance: () => reads.perf,
  usePlaybookMetrics: () => reads.playbooks,
}))

import { ActivityWidget } from '../activity-widget'
import { BoardGlanceWidget } from '../board-glance-widget'
import { AgentReportsWidget } from '../agent-reports-widget'
import { NeedsYouWidget } from '../needs-you-widget'
import { CostTrackerWidget } from '../cost-tracker-widget'
import { AgentPerformanceWidget } from '../agent-performance-widget'
import { PlaybookMetricsWidget } from '../playbook-metrics-widget'
import { NOT_LOADED_DASH, readFailed } from '../widget-read-state'

afterEach(() => {
  cleanup()
  for (const key of Object.keys(reads) as Array<keyof typeof reads>) reads[key] = FAILED
})

const dash = () => screen.getByLabelText('Not loaded')

describe('a failed read', () => {
  it('Activity: a dash and one line, not "All quiet" or "No recent activity"', () => {
    render(<ActivityWidget period="1d" />)
    expect(dash()).toHaveTextContent(NOT_LOADED_DASH)
    expect(dash()).toHaveClass('text-muted-foreground')
    expect(screen.getByRole('status')).toHaveTextContent('Activity could not be loaded.')
    expect(screen.queryByText(/All quiet/)).toBeNull()
    expect(screen.queryByText('No recent activity')).toBeNull()
  })

  it('Board at a glance: a dash, not "No tickets yet"', () => {
    render(<BoardGlanceWidget period="1d" />)
    expect(dash()).toHaveTextContent(NOT_LOADED_DASH)
    expect(screen.getByRole('status')).toHaveTextContent('The board could not be loaded.')
    expect(screen.queryByText('No tickets yet')).toBeNull()
  })

  it('Agent Reports: a dash, not "0 most recent"', () => {
    render(<AgentReportsWidget />)
    expect(dash()).toHaveTextContent(NOT_LOADED_DASH)
    expect(screen.queryByText('0 most recent')).toBeNull()
    expect(screen.getByRole('status')).toHaveTextContent('Agent reports could not be loaded.')
  })

  it('Needs you: a dash and a muted icon, never the healthy green', () => {
    const { container } = render(<NeedsYouWidget />)
    expect(dash()).toHaveTextContent(NOT_LOADED_DASH)
    const icon = container.querySelector('h3')?.previousElementSibling as Element
    expect(icon).toHaveClass('text-muted-foreground')
    expect(icon).not.toHaveClass('text-success')
  })

  it('Cost Tracker: a dash, not "0%" or "No cost data yet"', () => {
    render(<CostTrackerWidget period="1d" />)
    expect(dash()).toHaveTextContent(NOT_LOADED_DASH)
    expect(screen.queryByText(/^0%$/)).toBeNull()
    expect(screen.queryByText('No cost data yet')).toBeNull()
  })

  it('Agent Performance and Playbook Metrics: a dash, not an empty state', () => {
    render(<AgentPerformanceWidget period="1d" />)
    expect(dash()).toHaveTextContent(NOT_LOADED_DASH)
    expect(screen.queryByText('No agent activity')).toBeNull()
    cleanup()
    render(<PlaybookMetricsWidget period="1d" />)
    expect(dash()).toHaveTextContent(NOT_LOADED_DASH)
    expect(screen.queryByText('No playbook runs yet')).toBeNull()
  })
})

describe('loading keeps its look', () => {
  it('shows no dash while a read loads', () => {
    reads.feed = LOADING
    reads.board = LOADING
    reads.needs = LOADING
    render(<ActivityWidget period="1d" />)
    render(<BoardGlanceWidget period="1d" />)
    render(<NeedsYouWidget />)
    expect(screen.queryByLabelText('Not loaded')).toBeNull()
  })
})

describe('readFailed', () => {
  it('is true only for an error with nothing to show', () => {
    expect(readFailed({ isError: true })).toBe(true)
    expect(readFailed({ isError: true, data: { total: 1 } })).toBe(false)
    expect(readFailed({ isError: false })).toBe(false)
    expect(readFailed({})).toBe(false)
  })
})
