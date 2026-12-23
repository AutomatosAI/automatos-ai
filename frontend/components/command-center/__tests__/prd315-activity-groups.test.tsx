/**
 * PRD-315 4.1: Activity draws a day's repeats as one row, in both styles: it opens to show each run, each run still
 * opens what it did, a failed run is in view while the group is closed, and the counts are still counts of runs.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { ActivityFeedFilters, ActivityFeedItem } from '@/hooks/use-activity-api'

const nav = vi.hoisted(() => ({ push: vi.fn() }))
const feed = vi.hoisted(() => ({
  items: [] as ActivityFeedItem[], total: null as number | null, asked: [] as ActivityFeedFilters[], fails: false, refetch: vi.fn(),
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
  usePathname: () => '/command-center/activity',
}))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false, useIsTabletOrBelow: () => false }))
vi.mock('@/hooks/use-activity-api', () => ({
  activityQueryKeys: { all: ['activity'] },
  useActivityFeed: (filters: ActivityFeedFilters) => {
    feed.asked.push(filters)
    if (feed.fails) return { data: undefined, isLoading: false, isFetching: false, isError: true, refetch: feed.refetch }
    return { data: { items: feed.items, total: feed.total ?? feed.items.length }, isLoading: false, isFetching: false }
  },
}))
vi.mock('@/components/activity/execution-detail', () => ({
  ExecutionDetail: ({ item, onClose }: { item: ActivityFeedItem; onClose: () => void }) => (
    <button type="button" data-testid="execution-detail" onClick={onClose}>{item.id}</button>
  ),
}))

import { ActivityTab } from '../activity-tab'
import { ActivityFeed } from '@/components/activity/activity-feed'

const at = (hour: number, minute: number) => new Date(2026, 11, 4, hour, minute).toISOString()

function run(id: string, startedAt: string, overrides: Partial<ActivityFeedItem> = {}): ActivityFeedItem {
  return {
    id, type: 'recipe', name: 'Weekly digest', status: 'completed', started_at: startedAt, completed_at: null,
    duration_seconds: null, agent: null, agents: [], summary: `Summary of ${id}`, source_id: '7', source_url: null,
    trigger: 'scheduled', error_message: null, ...overrides,
  }
}

const RUNS = [run('recipe-a', at(12, 27)), run('recipe-b', at(12, 4)), run('recipe-c', at(11, 46))]
const FAILED_RUN = run('recipe-x', at(11, 0), { status: 'failed', error_message: 'The key was refused.' })
const TICKET = run('task-1', at(10, 0), { type: 'task', name: 'Price list', source_id: '9' })

const group = () => screen.getByTestId('activity-group')
/** The control that opens the group: the row itself on cards and in Classic, the name in the table. */
const groupButton = () => (group().tagName === 'BUTTON' ? group() : within(group()).getByRole('button'))
const runs = () => screen.queryAllByTestId('activity-run')

beforeEach(() => {
  feed.items = [...RUNS, TICKET]
  feed.total = null
  feed.asked = []
  feed.fails = false
  feed.refetch.mockReset()
})
afterEach(() => {
  cleanup()
  nav.push.mockReset()
})

function studioTable() {
  const drawn = render(<ActivityTab />)
  fireEvent.click(screen.getByRole('button', { name: /Table/ }))
  return drawn
}

describe.each([
  ["Studio's cards", () => render(<ActivityTab />)],
  ["Studio's table", studioTable],
  ["Classic's list", () => render(<ActivityFeed />)],
])('%s', (_style, draw) => {
  it('draws the repeats as one row that says how many and when the latest was', () => {
    draw()
    expect(group()).toHaveTextContent('Weekly digest')
    expect(group()).toHaveTextContent(/3 runs .*latest 12:27/)
    expect(group()).not.toHaveTextContent(/failed/)
    // The ticket is a row of its own; the three runs are not drawn.
    expect(runs()).toHaveLength(1)
    expect(runs()[0]).toHaveTextContent('Price list')
  })

  it('opens to show each run', () => {
    draw()
    expect(groupButton()).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(groupButton())
    expect(groupButton()).toHaveAttribute('aria-expanded', 'true')
    expect(runs()).toHaveLength(4)
    for (const { id } of RUNS) expect(screen.getByText(`Summary of ${id}`)).toBeInTheDocument()
  })

  it('says how many failed, and shows the failed run by itself while it is closed', () => {
    feed.items = [...RUNS, FAILED_RUN]
    draw()
    expect(group()).toHaveTextContent(/4 runs/)
    expect(group()).toHaveTextContent('1 failed')
    expect(groupButton()).toHaveAttribute('aria-expanded', 'false')
    expect(runs()).toHaveLength(1)
    expect(runs()[0]).toHaveTextContent('Summary of recipe-x')
  })
})

it("Studio's cards say when on a phone too, where the stylesheet drops the time", () => {
  render(<ActivityTab />)
  expect(within(runs()[0]).getByText(/^10:00 · Ticket/)).toHaveClass('ts', 'max-md:!block', 'max-md:col-start-2')
})

describe('each run still opens what it did', () => {
  it("Studio opens the run's own page", () => {
    render(<ActivityTab />)
    fireEvent.click(groupButton())
    expect(nav.push).not.toHaveBeenCalled()
    fireEvent.click(screen.getByText('Summary of recipe-b'))
    expect(nav.push).toHaveBeenCalledWith('/activity/execution?id=b&recipeId=7')
  })

  it('Classic opens it in place, and the group is still open on the way back', () => {
    render(<ActivityFeed />)
    fireEvent.click(groupButton())
    fireEvent.click(screen.getByText('Summary of recipe-b'))
    expect(screen.getByTestId('execution-detail')).toHaveTextContent('recipe-b')
    fireEvent.click(screen.getByTestId('execution-detail'))
    expect(groupButton()).toHaveAttribute('aria-expanded', 'true')
  })
})

describe('the counts and the pages are of runs', () => {
  it("Studio's pills and its line count every run, the failed one in Errors", () => {
    feed.items = [...RUNS, FAILED_RUN, TICKET]
    render(<ActivityTab />)
    expect(screen.getByRole('button', { name: /^All/ })).toHaveTextContent('All5')
    expect(screen.getByRole('button', { name: /^Playbooks/ })).toHaveTextContent('Playbooks4')
    expect(screen.getByTitle('Toggle errors-only filter')).toHaveTextContent('Errors1')
    expect(screen.getByText(/5 shown/)).toBeInTheDocument()
  })

  it("Studio's line and its row say the list was cut", () => {
    feed.total = feed.items.length + 1
    render(<ActivityTab />)
    expect(screen.getByText(new RegExp(`the newest ${feed.items.length}`))).toBeInTheDocument()
    expect(group()).toHaveTextContent(/3\+ runs/)
  })

  it("Classic's pages are asked for as before, and say which rows they hold", () => {
    feed.total = 45
    render(<ActivityFeed />)
    expect(screen.getByText(/^1 to \d+, newest first$/)).toBeInTheDocument()
    expect(group()).toHaveTextContent(/3\+ runs/)
    fireEvent.click(screen.getByRole('button', { name: 'Next page' }))
    expect(feed.asked[feed.asked.length - 1]).toMatchObject({ limit: 20, offset: 20 })
  })

  it('the filters ask the feed for the same rows as before', () => {
    render(<ActivityTab />)
    fireEvent.click(screen.getByTitle('Toggle errors-only filter'))
    expect(feed.asked).toContainEqual({ status: 'failed', period: '1d', limit: 100 })
  })
})

describe.each([
  ['Studio', () => render(<ActivityTab />)],
  ['Classic', () => render(<ActivityFeed />)],
])('a list that could not be read, in %s', (_style, draw) => {
  it('says so and offers to try again, and never that nothing happened', () => {
    feed.fails = true
    draw()
    expect(screen.getByRole('alert')).toHaveTextContent('Activity did not load')
    expect(screen.queryByText(/No activity yet|No events in this window/)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(feed.refetch).toHaveBeenCalledTimes(1)
  })
})
