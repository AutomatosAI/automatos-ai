/**
 * PRD-291 US-104 (D13, D17) — the Activity tab over doubles of its reads: Summary, Tasks and Usage from a performance
 * fixture with no Uptime, memory, CPU or workload anywhere; Recent activity asks the run feed with this agent's id
 * and links each row type; Reports lists and opens a report; Asks is absent and never read with rooms off, and
 * shown with rooms on, its four states in words and "Show more" sending `before`; each section's empty and failed
 * states leave the others standing; nothing is read while the tab is hidden; the old logs route is never called.
 */
import { readdirSync, readFileSync, statSync } from 'fs'
import path from 'path'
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
}))
vi.mock('@/hooks/use-activity-api', () => ({ useActivityFeed: world.useActivityFeed }))
vi.mock('@/hooks/use-reports-api', () => ({ useAgentReports: world.useAgentReports }))
vi.mock('@/components/activity/report-viewer', () => ({
  ReportViewer: ({ reportId }: { reportId: string | null }) => (reportId ? <div data-testid="report-viewer">{reportId}</div> : null),
}))

import ActivityTab from '../../activity-tab'
import { READABLE_CLASS } from '@/components/shared/page/columns'

const PERFORMANCE = {
  success_rate: 96.4, average_response_time: 3.8, total_tasks: 1284, completed_tasks: 1238, failed_tasks: 46,
  average_tokens_per_task: 3190, total_tokens_used: 4_100_000, total_cost: 38.2, total_requests: 2977,
  // The API no longer sends these three (US-304). They stay here: the test below proves the tab draws none of them.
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

// US-306: a chat the agent answered in, between the others as the feed orders it.
const CHAT_ID = '6a0f3c1e-2b4d-4e8f-9a1b-0291c0a7c4a7'

const FEED = [
  item('routine-1', 'routine'),
  item(CHAT_ID, 'chat', { name: 'Launch plan', source_id: CHAT_ID, source_url: `/chat/${CHAT_ID}` }),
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
    expect(within(section('recent')).getAllByTestId('recent-activity-row')).toHaveLength(5)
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
      `/chat?chatId=${CHAT_ID}`,
      '/deliverables/explorer?path=r.md',
      '/activity/execution?id=77&recipeId=3',
      '/command-center/board?task_id=9',
    ])
    expect(within(rows[3]).getByText('Playbook')).toBeTruthy()
    expect(within(rows[4]).getByText('#0009 · Run')).toBeTruthy()
    expect(within(rows[4]).getByText('Blocked')).toBeTruthy()
    expect(section('recent').textContent).not.toMatch(/recipe/i)
  })

  it("lists a chat the agent answered in as Chat, with the chat's title as its link, in the feed's order", () => {
    renderTab()
    const rows = within(section('recent')).getAllByTestId('recent-activity-row')
    expect(rows.map((row) => row.getAttribute('data-type'))).toEqual(['routine', 'chat', 'routine', 'recipe', 'task'])
    expect(within(rows[1]).getByText('Chat')).toBeTruthy()
    expect(within(rows[1]).getByRole('link', { name: 'Launch plan' }).getAttribute('href')).toBe(`/chat?chatId=${CHAT_ID}`)
    expect(section('recent').textContent).toContain('Chats it answered')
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
    expect(within(section('recent')).getByText('No chats, routines, Playbook runs or tickets in the last 30 days.')).toBeTruthy()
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

// PRD-291 US-307 (D24): Replies in rooms is absent and never read with rooms off; with rooms on its rows link the room,
// show the excerpt and page back with `before`; its empty and failed states leave Asks and the rest standing.
function reply(id: string, title: string, excerpt: string) {
  return { id, room: { id: `room-${id}`, title }, createdAt: NOW, excerpt }
}

function answerRepliesWith(replies: (path: string) => unknown) {
  const asksAnswer = world.get.getMockImplementation()
  world.get.mockImplementation((path: string) => (
    path.startsWith('/api/rooms/replies') ? replies(path) : asksAnswer?.(path)
  ))
}

describe('Replies in rooms (US-307)', () => {
  it('is absent and never read while rooms are off', () => {
    renderTab()
    expect(screen.queryByTestId('activity-section-replies')).toBeNull()
    expect(calledPaths().some((path) => path.includes('/api/rooms/replies'))).toBe(false)
  })

  it('lists the replies with the room as a link and the excerpt, and pages back with before', async () => {
    world.rooms = true
    answerRepliesWith((path) => Promise.resolve(path.includes('before=')
      ? { replies: [reply('m3', 'Pricing', 'Third.')], hasMore: false, nextBefore: null }
      : { replies: [reply('m1', 'Launch', 'Ten euros.'), reply('m2', 'Pricing', 'Second.')], hasMore: true, nextBefore: 'm2' }))
    renderTab()
    const rows = await waitFor(() => {
      const found = within(section('replies')).getAllByTestId('reply-row')
      expect(found).toHaveLength(2)
      return found
    })
    expect(world.get).toHaveBeenCalledWith('/api/rooms/replies?agent_id=12')
    expect(within(rows[0]).getByRole('link', { name: 'Launch' }).getAttribute('href')).toBe('/rooms?room=room-m1')
    expect(within(rows[0]).getByTestId('reply-excerpt').textContent).toBe('Ten euros.')
    fireEvent.click(within(section('replies')).getByRole('button', { name: 'Show more' }))
    await waitFor(() => expect(within(section('replies')).getAllByTestId('reply-row')).toHaveLength(3))
    expect(world.get).toHaveBeenCalledWith('/api/rooms/replies?agent_id=12&before=m2')
    expect(within(section('asks')).getAllByTestId('ask-row')).toHaveLength(4)
  })

  it('says so in one line when there are none, and plainly when the read fails, leaving Asks standing', async () => {
    world.rooms = true
    answerRepliesWith(() => Promise.resolve({ replies: [], hasMore: false, nextBefore: null }))
    renderTab()
    expect(await within(section('replies')).findByText('No replies in your rooms yet')).toBeTruthy()
    cleanup()
    answerRepliesWith(() => Promise.reject(new Error('HTTP 500')))
    renderTab()
    expect(await within(section('replies')).findByText("This agent's replies in rooms did not load.")).toBeTruthy()
    expect(within(section('replies')).getByRole('button', { name: 'Retry' })).toBeTruthy()
    await waitFor(() => expect(within(section('asks')).getAllByTestId('ask-row')).toHaveLength(4))
    expect(within(section('summary')).getByText('96.4%')).toBeTruthy()
  })

  it('expands a reply inline to show full markdown, thinking and receipts, and collapses back to the excerpt', async () => {
    world.rooms = true
    const fullReply = {
      id: 'm-full',
      room: { id: 'room-full', title: 'Launch' },
      createdAt: NOW,
      excerpt: 'Summary excerpt...',
      parts: [
        { type: 'reasoning', reasoning: 'Checked all metrics first.' },
        {
          type: 'receipts',
          receipts: [
            {
              action: 'tasks.update',
              kind: 'write',
              status: 'done',
              subject: '#0422',
              effect: 'moved to Done',
              link: '/command-center/board?task_id=422',
              reason: null,
            },
          ],
        },
        { type: 'text', text: '**Full answer** with details.' },
      ],
    }
    answerRepliesWith(() => Promise.resolve({ replies: [fullReply], hasMore: false, nextBefore: null }))
    renderTab()
    const row = await waitFor(() => within(section('replies')).getByTestId('reply-row'))
    const toggle = within(row).getByRole('button', { name: 'Show reply' })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    expect(toggle.getAttribute('aria-controls')).toBeNull()
    expect(within(row).getByTestId('reply-excerpt').textContent).toBe('Summary excerpt...')
    expect(within(row).queryByTestId('reply-expanded-body')).toBeNull()

    fireEvent.click(toggle)
    const hideToggle = within(row).getByRole('button', { name: 'Hide reply' })
    expect(hideToggle.getAttribute('aria-expanded')).toBe('true')
    expect(hideToggle.getAttribute('aria-controls')).toBe('reply-body-m-full')
    const expanded = within(row).getByTestId('reply-expanded-body')
    expect(expanded.querySelector('strong')?.textContent).toBe('Full answer')
    expect(within(expanded).getByTestId('reasoning-block')).toBeTruthy()
    expect(within(expanded).getByText('Thought process')).toBeTruthy()
    expect(within(expanded).getByTestId('receipts-block')).toBeTruthy()
    expect(within(expanded).getByText('#0422: moved to Done')).toBeTruthy()

    fireEvent.click(within(row).getByRole('button', { name: 'Hide reply' }))
    expect(within(row).getByRole('button', { name: 'Show reply' }).getAttribute('aria-expanded')).toBe('false')
    expect(within(row).queryByTestId('reply-expanded-body')).toBeNull()
    expect(within(row).getByTestId('reply-excerpt').textContent).toBe('Summary excerpt...')
  })

  it('falls back to the excerpt when parts are absent on expansion', async () => {
    world.rooms = true
    answerRepliesWith(() => Promise.resolve({ replies: [reply('m-no-parts', 'Launch', 'Plain excerpt.')], hasMore: false, nextBefore: null }))
    renderTab()
    const row = await waitFor(() => within(section('replies')).getByTestId('reply-row'))
    fireEvent.click(within(row).getByRole('button', { name: 'Show reply' }))
    expect(within(row).getByTestId('reply-expanded-body').textContent).toContain('Plain excerpt.')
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
    expect(calledPaths().some((path) => path.includes('/logs'))).toBe(false)
  })
})

// PRD-291 §4.9a (US-405): laid out from the tab's own width, with no side column. jsdom has no layout, so these
// read structure, classes and inline styles, and the sources for viewport breakpoint classes.
const VIEWPORT_BREAKPOINT = /(?:^|\s|["'`])(?:sm|md|lg|xl|2xl):/
const TABS_DIR = path.resolve(__dirname, '..', '..')

/** The Activity tab's own sources: activity-tab.tsx and every source file under activity/, tests left out. */
function activitySources(dir: string = path.join(TABS_DIR, 'activity')): readonly string[] {
  return readdirSync(dir).flatMap((name) => {
    const full = path.join(dir, name)
    if (statSync(full).isDirectory()) return name === '__tests__' ? [] : activitySources(full)
    return /\.tsx?$/.test(name) ? [full] : []
  })
}

function breakpointClassesUnder(root: Element): readonly string[] {
  return [root, ...Array.from(root.querySelectorAll('*'))]
    .flatMap((element) => (element.getAttribute('class') ?? '').split(/\s+/))
    .filter((c) => /^(?:sm|md|lg|xl|2xl):/.test(c))
}

describe('the layout (§4.9a)', () => {
  it('puts Summary, Tasks and Usage in one wrapping row, in that order, each group growing with its count', () => {
    renderTab()
    const row = within(section('summary')).getByTestId('activity-numbers')
    expect(row).toHaveClass('flex', 'flex-wrap')
    const groups = Array.from(row.children) as HTMLElement[]
    expect(groups.map((group) => group.getAttribute('data-testid'))).toEqual(['stat-row-summary', 'stat-row-tasks', 'stat-row-usage'])
    expect(groups.map((group) => group.style.flexGrow)).toEqual(['3', '2', '4'])
    expect(groups.map((group) => within(group).getAllByTestId('stat-cell').length)).toEqual([3, 2, 4])
    expect(within(groups[1]).getByText('Tickets')).toBeTruthy()
    expect(within(groups[2]).getByText('Usage')).toBeTruthy()
  })

  it("fills a group with its numbers, which wrap inside the group, and keeps a label and value inside its cell", () => {
    renderTab()
    const usage = within(section('summary')).getByTestId('stat-row-usage')
    expect(within(usage).getByTestId('stat-cells')).toHaveClass('flex', 'flex-wrap')
    for (const cell of within(usage).getAllByTestId('stat-cell')) {
      expect(cell).toHaveClass('min-w-0', 'grow')
    }
    expect(within(usage).getByText('Total tokens used')).toHaveClass('break-words')
    expect(within(usage).getByText('4.1M')).toHaveClass('break-words')
  })

  it('shares one pair between Recent activity and Reports; with rooms off there is no second pair', () => {
    renderTab()
    const pairs = screen.getAllByTestId('tab-pair')
    expect(pairs).toHaveLength(1)
    expect(Array.from(pairs[0].children)).toEqual([section('recent'), section('reports')])
    expect(screen.queryByTestId('activity-section-asks')).toBeNull()
  })

  it('with rooms on, puts Asks beside Replies in rooms in a second pair, after the first', async () => {
    world.rooms = true
    renderTab()
    const pairs = screen.getAllByTestId('tab-pair')
    expect(pairs).toHaveLength(2)
    expect(Array.from(pairs[0].children)).toEqual([section('recent'), section('reports')])
    expect(Array.from(pairs[1].children)).toEqual([section('asks'), section('replies')])
    expect(pairs[0].compareDocumentPosition(pairs[1]) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    await waitFor(() => expect(within(section('asks')).getAllByTestId('ask-row')).toHaveLength(4))
  })

  it('draws no side column, and its section hints are held to the readable measure', async () => {
    world.rooms = true
    renderTab()
    expect(screen.queryByTestId('tab-columns')).toBeNull()
    expect(screen.queryByTestId('tab-side')).toBeNull()
    const captions = screen.getAllByTestId('activity-caption')
    expect(captions.length).toBeGreaterThanOrEqual(4)
    for (const caption of captions) expect(caption).toHaveClass(READABLE_CLASS)
    await waitFor(() => expect(within(section('asks')).getAllByTestId('ask-row')).toHaveLength(4))
  })

  it('draws nothing, and so no pair, while it is hidden', () => {
    world.rooms = true
    renderTab(false)
    expect(screen.queryByTestId('tab-pair')).toBeNull()
    expect(screen.queryByTestId('activity-numbers')).toBeNull()
    expect(screen.getByTestId('agent-tab-activity').children).toHaveLength(0)
  })

  it('uses no viewport breakpoint class, in what it draws or in its sources', async () => {
    world.rooms = true
    renderTab()
    await waitFor(() => expect(within(section('asks')).getAllByTestId('ask-row')).toHaveLength(4))
    expect(breakpointClassesUnder(screen.getByTestId('agent-tab-activity'))).toEqual([])
    const files = [path.join(TABS_DIR, 'activity-tab.tsx'), ...activitySources()]
    const withBreakpoints = files
      .filter((file) => VIEWPORT_BREAKPOINT.test(readFileSync(file, 'utf8')))
      .map((file) => path.relative(TABS_DIR, file))
    expect(withBreakpoints).toEqual([])
  })
})
