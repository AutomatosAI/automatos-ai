/**
 * PRD-292 §4.8 — Activity opens filtered by the status its address names, in both styles: `?status=failed` (the
 * Errors card's link) starts Studio's stream with the Errors pill on and Classic's with Needs Attention; a value the
 * filter does not offer is ignored.
 *
 * PRD-292 §4.7 — the stream speaks in plain words: the pill says Tasks (the feed's `task` rows are board tickets), a row
 * reads Playbook, Routine or Chat, a status reads as a word (Failed, never ERR; Done, never "cooked").
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ActivityFeedFilters, ActivityFeedItem } from '@/hooks/use-activity-api'

const nav = vi.hoisted(() => ({ search: '' }))
const feed = vi.hoisted(() => ({ items: [] as ActivityFeedItem[], calls: [] as ActivityFeedFilters[] }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(nav.search),
  usePathname: () => '/command-center/activity',
}))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false, useIsTabletOrBelow: () => false }))
vi.mock('@/hooks/use-activity-api', () => ({
  activityQueryKeys: { all: ['activity'] },
  useActivityFeed: (filters: ActivityFeedFilters) => {
    feed.calls.push(filters)
    return { data: { items: feed.items, total: feed.items.length }, isLoading: false, isFetching: false }
  },
}))
vi.mock('@/components/activity/execution-detail', () => ({ ExecutionDetail: () => null }))

import { ACTIVITY_STATUS_PARAM, statusFromAddress } from '../use-address-status'
import { ActivityTab } from '../activity-tab'
import { ActivityFeed } from '@/components/activity/activity-feed'

function row(overrides: Partial<ActivityFeedItem>): ActivityFeedItem {
  return {
    id: 'x-1', type: 'chat', name: 'A row', status: 'completed', started_at: '2026-12-04T10:00:00Z', completed_at: null,
    duration_seconds: null, agent: null, agents: [], summary: '', source_id: '7', source_url: null, trigger: 'manual',
    error_message: null, ...overrides,
  }
}

const statuses = () => feed.calls.map((filters) => filters.status ?? null)

afterEach(() => {
  cleanup()
  nav.search = ''
  feed.items = []
  feed.calls = []
})

describe('statusFromAddress — only a value the filter offers', () => {
  it('reads the offered value, and ignores anything else', () => {
    expect(ACTIVITY_STATUS_PARAM).toBe('status')
    expect(statusFromAddress(new URLSearchParams('status=failed'), ['failed'])).toBe('failed')
    expect(statusFromAddress(new URLSearchParams('status=bogus'), ['failed'])).toBeNull()
    expect(statusFromAddress(new URLSearchParams('status=FAILED'), ['failed'])).toBeNull()
    expect(statusFromAddress(new URLSearchParams(''), ['failed'])).toBeNull()
    expect(statusFromAddress(null, ['failed'])).toBeNull()
  })
})

describe("Studio's Activity reads ?status=", () => {
  it('?status=failed starts with the Errors pill on and asks the feed for failed rows', () => {
    nav.search = '?status=failed'
    render(<ActivityTab />)
    expect(screen.getByTitle('Toggle errors-only filter')).toHaveClass('on')
    expect(statuses()).toContain('failed')
  })

  it('follows the address while it stays mounted (the Errors card clicked on Activity, then Back)', () => {
    const { rerender } = render(<ActivityTab />)
    expect(screen.getByTitle('Toggle errors-only filter')).not.toHaveClass('on')
    nav.search = '?status=failed'
    rerender(<ActivityTab />)
    expect(screen.getByTitle('Toggle errors-only filter')).toHaveClass('on')
    expect(statuses()).toContain('failed')
    nav.search = ''
    rerender(<ActivityTab />)
    expect(screen.getByTitle('Toggle errors-only filter')).not.toHaveClass('on')
  })

  it("Classic's stream follows the address while it stays mounted", () => {
    const { rerender } = render(<ActivityFeed />)
    nav.search = '?status=failed'
    rerender(<ActivityFeed />)
    const asked = statuses()
    expect(asked[asked.length - 1]).toBe('failed')
  })

  it('an unknown value is ignored: Errors off, no status asked for', () => {
    nav.search = '?status=bogus'
    render(<ActivityTab />)
    expect(screen.getByTitle('Toggle errors-only filter')).not.toHaveClass('on')
    expect(statuses().every((status) => status === null)).toBe(true)
  })

  it('turning Errors off afterwards widens the stream again', () => {
    nav.search = '?status=failed'
    render(<ActivityTab />)
    feed.calls = []
    fireEvent.click(screen.getByTitle('Toggle errors-only filter'))
    expect(screen.getByTitle('Toggle errors-only filter')).not.toHaveClass('on')
    expect(statuses().every((status) => status === null)).toBe(true)
  })
})

describe("Classic's Activity reads ?status=", () => {
  it('?status=failed starts the stream on failed rows', () => {
    nav.search = '?status=failed'
    render(<ActivityFeed />)
    expect(statuses()[0]).toBe('failed')
  })

  it.each(['?status=bogus', '?status=', ''])('%s is ignored: no status asked for', (search) => {
    nav.search = search
    render(<ActivityFeed />)
    expect(statuses()[0]).toBeNull()
  })
})

describe("Studio's stream in words", () => {
  it('the pill says Tasks, a row reads Playbook, and the stream says how often it updates', () => {
    feed.items = [row({ id: 'recipe-1', type: 'recipe', name: 'Weekly digest' })]
    render(<ActivityTab />)
    expect(screen.getByText('Tickets')).toBeInTheDocument()
    expect(screen.queryByText('Tool calls')).not.toBeInTheDocument()
    expect(screen.getByText(/· Playbook$/)).toBeInTheDocument()
    expect(screen.queryByText(/· recipe$/)).not.toBeInTheDocument()
    expect(screen.getByText(/updates every minute/)).toBeInTheDocument()
    expect(screen.queryByText(/tick 60s/)).not.toBeInTheDocument()
  })

  it("the table's status pill reads the status, never the tone's code", () => {
    feed.items = [
      row({ id: 'recipe-1', type: 'recipe', name: 'Weekly digest', status: 'failed' }),
      row({ id: 'routine-2', type: 'routine', name: 'Morning check', status: 'completed' }),
    ]
    render(<ActivityTab />)
    fireEvent.click(screen.getByRole('button', { name: /Table/ }))
    expect(screen.getByText('● FAILED')).toBeInTheDocument()
    expect(screen.getByText('● COMPLETED')).toBeInTheDocument()
    expect(screen.getByText('Playbook')).toBeInTheDocument()
    expect(screen.getByText('Routine')).toBeInTheDocument()
    for (const code of ['● ERR', '● OK']) expect(screen.queryByText(code)).not.toBeInTheDocument()
  })
})

describe("Classic's stream in words", () => {
  it('a row reads Done or Needs Attention, never cooked or burnt', () => {
    feed.items = [
      row({ id: 'chat-1', name: 'Planning chat', status: 'completed' }),
      row({ id: 'chat-2', name: 'Broken chat', status: 'failed' }),
    ]
    render(<ActivityFeed />)
    expect(screen.getByText('Done')).toBeInTheDocument()
    expect(screen.getByText('Needs Attention')).toBeInTheDocument()
    for (const word of ['cooked', 'burnt', 'cooking']) expect(screen.queryByText(word)).not.toBeInTheDocument()
  })

  it('the empty stream names Playbook with its capital', () => {
    render(<ActivityFeed />)
    expect(screen.getByText(/run a Playbook to see/)).toBeInTheDocument()
  })
})
