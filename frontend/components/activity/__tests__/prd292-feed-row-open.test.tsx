/**
 * PRD-292 §4.1 (US-103) — Classic's Activity section took over the old History tab, whose rows opened the run in
 * ExecutionDetail (Re-run, Edit Playbook, the live run). A Playbook run and a routine still open there; a chat, a
 * ticket or a Mission still opens the thing itself.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ActivityFeedItem } from '@/hooks/use-activity-api'

const nav = vi.hoisted(() => ({ push: vi.fn() }))
const feed = vi.hoisted(() => ({ items: [] as ActivityFeedItem[] }))

// PRD-292 §4.8: the stream reads `?status=` from the address.
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityFeed: () => ({ data: { items: feed.items, total: feed.items.length }, isLoading: false, isFetching: false }),
}))
vi.mock('../execution-detail', () => ({
  ExecutionDetail: ({ item }: { item: ActivityFeedItem }) => <div data-testid="execution-detail">{item.id}</div>,
}))

import { ActivityFeed } from '../activity-feed'

function row(overrides: Partial<ActivityFeedItem>): ActivityFeedItem {
  return {
    id: 'x-1',
    type: 'chat',
    name: 'A row',
    status: 'completed',
    started_at: null,
    completed_at: null,
    duration_seconds: null,
    agent: null,
    agents: [],
    summary: '',
    source_id: '7',
    source_url: '/chat?chatId=7',
    trigger: 'manual',
    error_message: null,
    ...overrides,
  }
}

afterEach(() => {
  cleanup()
  nav.push.mockReset()
  feed.items = []
})

describe('a Classic Activity row opens where the old History tab opened it', () => {
  it.each([
    ['a Playbook run', row({ id: 'recipe-55', type: 'recipe', name: 'Weekly digest', source_id: '9' })],
    ['a routine', row({ id: 'routine-3', type: 'routine', name: 'Morning check' })],
  ])('%s opens inline in ExecutionDetail, not another page', (_label, item) => {
    feed.items = [item]
    render(<ActivityFeed />)
    fireEvent.click(screen.getByText(item.name))
    expect(screen.getByTestId('execution-detail').textContent).toBe(item.id)
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('a chat still opens the chat itself', () => {
    feed.items = [row({ id: 'chat-7', type: 'chat', name: 'Planning chat' })]
    render(<ActivityFeed />)
    fireEvent.click(screen.getByText('Planning chat'))
    expect(nav.push).toHaveBeenCalledTimes(1)
    expect(screen.queryByTestId('execution-detail')).toBeNull()
  })
})
