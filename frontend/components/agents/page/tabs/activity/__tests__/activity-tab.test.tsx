/**
 * PRD-290 US-104 (D13, D17) — the Activity tab over doubles of its reads: Summary, Tasks and Usage from a performance
 * fixture with no Uptime, memory, CPU or workload anywhere; Recent activity asks the run feed with this agent's id
 * and links each row type; Reports lists and opens a report; Asks is absent and never read with rooms off, and
 * shown with rooms on, its four states in words and "Show more" sending `before`; each section's empty and failed
 * states leave the others standing; nothing is read while the tab is hidden; the old logs route is never called.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  rooms: false,
  performance: undefined as unknown,
  performanceError: null as unknown,
  feedItems: [] as unknown[],
  feedTotal: 0,
  feedError: null as unknown,
  reports: [] as unknown[],
  reportsError: null as unknown,
  refetch: vi.fn(),
  get: vi.fn(),
  request: vi.fn(),
  useAgentPerformance: vi.fn(),
  useAgentLogs: vi.fn(),
  useActivityFeed: vi.fn(),
  useAgentReports: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: { get: world.get, request: world.request } }))
vi.mock('next/link', () => ({
  default: ({ href, children, className }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} className={className}>{children}</a>
  ),
}))
vi.mock('../../../agent-page-context', () => ({ useAgentPage: () => ({ agentId: 12, canEdit: true }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: 'editor', rooms: world.rooms }, canEdit: true }),
}))
vi.mock('@/hooks/use-agent-api', () => ({
  useAgentPerformance: world.useAgentPerformance,
  useAgentLogs: world.useAgentLogs,
}))
vi.mock('@/hooks/use-activity-api', () => ({ useActivityFeed: world.useActivityFeed }))
vi.mock('@/hooks/use-reports-api', () => ({ useAgentReports: world.useAgentReports }))
vi.mock('@/components/activity/report-viewer', () => ({
  ReportViewer: ({ reportId }: { reportId: string | null }) => (reportId ? <div data-testid="report-viewer">{reportId}</div> : null),
}))

import ActivityTab from '../../activity-tab'

const PERFORMANCE = {
  success_rate: 96.4, average_response_time: 3.8, total_tasks: 1284, completed_tasks: 1238, failed_tasks: 46,
  average_tokens_per_task: 3190, total_tokens_used: 4_100_000, total_cost: 38.2, total_requests: 2977,
  uptime_percentage: 99.8, average_memory_usage: 0, average_cpu_usage: 0,
}

const NOW = new Date().toISOString()

function item(id: string, type: string, extra: Record<string, unknown> = {}) {
  return {
    id, type, name: 'Run', status: 'completed', started_at: NOW, completed_at: null, duration_seconds: null,
    agent: { id: 12, name: 'Ada', avatar_url: null }, agents: [], summary: '', source_id: null, source_url: null,
    trigger: null, error_message: null, ...extra,
  }
}

const FEED = [
  item('routine-1', 'routine'),
  item('routine-2', 'routine', { source_url: '/deliverables/explorer?path=r.md' }),
  item('recipe-77', 'recipe', { source_id: '3' }),
  item('task-9', 'task', { source_id: '9', number: '#0009', board_status: 'blocked', status: 'failed' }),
]

const REPORTS = [
  { id: 'rep-1', title: 'November payment run', status: 'ok', grade: 4, created_at: NOW },
  { id: 'rep-2', title: 'Duplicate invoice check', status: 'warning', grade: null, created_at: NOW },
]

function ask(id: string, state: string, direction: 'sent' | 'received') {
  return {
    id, direction, other: { type: 'agent', id: 4, name: 'Scout' }, room: { id: 'r1', title: 'Launch' }, state,
    createdAt: NOW, answeredAt: null,
  }
}

function query(data: unknown, error: unknown = null) {
  return { data: error ? undefined : data, error, isLoading: false, isFetching: false, refetch: world.refetch }
}

function renderTab(active = true) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ActivityTab active={active} />
    </QueryClientProvider>,
  )
}

function section(id: string) {
  return screen.getByTestId(`activity-section-${id}`)
}

function calledPaths(): string[] {
  return [...world.get.mock.calls, ...world.request.mock.calls].map((call) => String(call[0]))
}

beforeEach(() => {
  vi.spyOn(console, 'error').mockImplementation(() => {})
  Object.assign(world, {
    rooms: false, performance: PERFORMANCE, performanceError: null, feedItems: FEED, feedTotal: FEED.length,
    feedError: null, reports: REPORTS, reportsError: null,
  })
  world.useAgentPerformance.mockImplementation(() => query(world.performance, world.performanceError))
  world.useActivityFeed.mockImplementation(() => query({ items: world.feedItems, total: world.feedTotal, limit: 20, offset: 0 }, world.feedError))
  world.useAgentReports.mockImplementation(() => query({ success: true, reports: world.reports, total: world.reports.length, limit: 10, offset: 0 }, world.reportsError))
  world.get.mockImplementation((path: string) => Promise.resolve(
    path.includes('before=')
      ? { asks: [ask('a5', 'waiting', 'sent')], hasMore: false, nextBefore: null }
      : {
          asks: [ask('a1', 'waiting', 'sent'), ask('a2', 'answered', 'received'), ask('a3', 'refused', 'sent'), ask('a4', 'timed_out', 'received')],
          hasMore: true,
          nextBefore: 'a4',
        },
  ))
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

describe('Summary, Tasks and Usage', () => {
  it('shows the measured numbers and no Uptime, memory, CPU or workload', () => {
    const { container } = renderTab()
    const summary = section('summary')
    for (const text of ['96.4%', '3.8 s', '46', '4.1M', '$38.20', '3,190', '2,977']) {
      expect(within(summary).getByText(text)).toBeTruthy()
    }
    expect(within(summary).getAllByText('1,238')).toHaveLength(2)
    expect(world.useAgentPerformance).toHaveBeenCalledWith('12')
    expect(container.textContent).not.toMatch(/uptime|99\.8|memory|cpu|workload/i)
  })

  it('says the numbers did not load, with Retry, and leaves the other sections standing', () => {
    world.performanceError = new Error('HTTP 500')
    renderTab()
    expect(within(section('summary')).getByText("This agent's numbers did not load.")).toBeTruthy()
    fireEvent.click(within(section('summary')).getByRole('button', { name: 'Retry' }))
    expect(world.refetch).toHaveBeenCalled()
    expect(within(section('recent')).getAllByTestId('recent-activity-row')).toHaveLength(4)
    expect(within(section('reports')).getAllByTestId('report-row')).toHaveLength(2)
  })
})

describe('Recent activity', () => {
  it("asks the run feed for this agent's items and links each row type", () => {
    renderTab()
    expect(world.useActivityFeed).toHaveBeenCalledWith(expect.objectContaining({ agentId: 12, limit: 20, offset: 0, period: '30d' }))
    const rows = within(section('recent')).getAllByTestId('recent-activity-row')
    const hrefOf = (row: HTMLElement) => within(row).queryByRole('link')?.getAttribute('href') ?? null
    expect(rows.map(hrefOf)).toEqual([
      null,
      '/deliverables/explorer?path=r.md',
      '/activity/execution?id=77&recipeId=3',
      '/command-center?tab=board&task_id=9',
    ])
    expect(within(rows[2]).getByText('Playbook')).toBeTruthy()
    expect(within(rows[3]).getByText('#0009 · Run')).toBeTruthy()
    expect(within(rows[3]).getByText('Blocked')).toBeTruthy()
    expect(section('recent').textContent).not.toMatch(/recipe/i)
  })

  it('reads the next page by offset on Show more', () => {
    world.feedTotal = 30
    renderTab()
    fireEvent.click(within(section('recent')).getByRole('button', { name: 'Show more' }))
    expect(world.useActivityFeed).toHaveBeenCalledWith(expect.objectContaining({ agentId: 12, offset: 20 }))
  })

  it('says so in one line when the agent has done nothing, and plainly when the read fails', () => {
    world.feedItems = []
    world.feedTotal = 0
    renderTab()
    expect(within(section('recent')).getByText('No routines, Playbook runs or tasks in the last 30 days.')).toBeTruthy()
    cleanup()
    world.feedError = new Error('HTTP 500')
    renderTab()
    expect(within(section('recent')).getByText('Recent activity did not load.')).toBeTruthy()
    expect(within(section('recent')).getByRole('button', { name: 'Retry' })).toBeTruthy()
    expect(within(section('summary')).getByText('96.4%')).toBeTruthy()
  })
})

describe('Reports', () => {
  it('lists the reports with their summary and opens one in the report viewer', () => {
    renderTab()
    const reports = section('reports')
    expect(within(reports).getAllByTestId('report-row')).toHaveLength(2)
    expect(within(within(reports).getAllByTestId('report-row')[0]).getByText('4/5')).toBeTruthy()
    expect(world.useAgentReports).toHaveBeenCalledWith(12, { period: '30d', limit: 10, offset: 0 })
    fireEvent.click(within(reports).getByText('November payment run'))
    expect(screen.getByTestId('report-viewer').textContent).toBe('rep-1')
  })

  it('says when there are none, and when the read fails', () => {
    world.reports = []
    renderTab()
    expect(within(section('reports')).getByText(/No reports yet/)).toBeTruthy()
    cleanup()
    world.reportsError = new Error('HTTP 500')
    renderTab()
    expect(within(section('reports')).getByText("This agent's reports did not load.")).toBeTruthy()
  })
})

describe('Asks (D17)', () => {
  it('is absent and never read while rooms are off', () => {
    renderTab()
    expect(screen.queryByTestId('activity-section-asks')).toBeNull()
    expect(calledPaths().some((path) => path.includes('/api/rooms/asks'))).toBe(false)
  })

  it('shows the four states in words, the other agent and the room as links, and pages back with before', async () => {
    world.rooms = true
    renderTab()
    const asks = await waitFor(() => {
      const rows = within(section('asks')).getAllByTestId('ask-row')
      expect(rows).toHaveLength(4)
      return rows
    })
    expect(world.get).toHaveBeenCalledWith('/api/rooms/asks?agent_id=12')
    expect(asks.map((row) => within(row).getByTestId('ask-state').textContent)).toEqual(['waiting', 'answered', 'refused', 'timed out'])
    expect(asks[0].textContent).toContain('Asked Scout in Launch')
    expect(asks[1].textContent).toContain('Asked by Scout in Launch')
    expect(within(asks[0]).getByRole('link', { name: 'Scout' }).getAttribute('href')).toBe('/agents/4')
    expect(within(asks[0]).getByRole('link', { name: 'Launch' }).getAttribute('href')).toBe('/rooms?room=r1')
    fireEvent.click(within(section('asks')).getByRole('button', { name: 'Show more' }))
    await waitFor(() => expect(within(section('asks')).getAllByTestId('ask-row')).toHaveLength(5))
    expect(world.get).toHaveBeenCalledWith('/api/rooms/asks?agent_id=12&before=a4')
  })

  it('says "No asks yet" when there are none, and plainly when the read fails', async () => {
    world.rooms = true
    world.get.mockResolvedValue({ asks: [], hasMore: false, nextBefore: null })
    renderTab()
    expect(await within(section('asks')).findByText('No asks yet')).toBeTruthy()
    cleanup()
    world.get.mockRejectedValue(new Error('HTTP 500'))
    renderTab()
    expect(await within(section('asks')).findByText("This agent's asks did not load.")).toBeTruthy()
    expect(within(section('summary')).getByText('96.4%')).toBeTruthy()
  })
})

describe('the tab as a whole', () => {
  it('reads nothing while it is hidden', () => {
    world.rooms = true
    renderTab(false)
    expect(world.useAgentPerformance).not.toHaveBeenCalled()
    expect(world.useActivityFeed).not.toHaveBeenCalled()
    expect(world.useAgentReports).not.toHaveBeenCalled()
    expect(world.get).not.toHaveBeenCalled()
  })

  it('never calls the old logs route', async () => {
    world.rooms = true
    renderTab()
    await waitFor(() => expect(world.get).toHaveBeenCalled())
    expect(world.useAgentLogs).not.toHaveBeenCalled()
    expect(calledPaths().some((path) => path.includes('/logs'))).toBe(false)
  })
})
