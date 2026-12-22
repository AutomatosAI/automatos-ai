/**
 * PRD-315 2.19, 3.4 and 3.6: the bell's count is written in the colour that goes with its fill; its panel
 * goes on past the first twenty; and a list that did not load says so, never "You're all caught up."
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { NotificationRow } from '@/hooks/use-notifications-api'

const api = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))

import { NotificationBell } from '../notification-bell'

const UNREAD = '/api/notifications/unread-count'

function notice(number: number): NotificationRow {
  return {
    id: `n-${number}`, workspace_id: 'ws-1', user_id: null, event_type: 'task_complete', title: `Notice ${number}`,
    message: null, link_type: null, link_id: null, agent_id: null, agent_name: null, status: 'ok',
    read_at: null, dismissed_at: null, created_at: '2026-10-01T09:00:00Z',
  }
}

/** A server with `held` notices, newest first, answering the page it is asked for; `arrived` more came in above them. */
function serverWith(held: number, arrived = 0) {
  const total = held + arrived
  api.request.mockImplementation((path: string) => {
    if (path === UNREAD) return Promise.resolve({ success: true, count: total })
    const asked = new URLSearchParams(path.split('?')[1])
    const [limit, offset] = [Number(asked.get('limit')), Number(asked.get('offset'))]
    const notifications = Array.from({ length: Math.max(0, Math.min(limit, total - offset)) }, (_, at) => notice(offset + at + 1 - arrived))
    return Promise.resolve({ success: true, notifications, total, limit, offset })
  })
}

function listFails() {
  api.request.mockImplementation((path: string) =>
    path === UNREAD ? Promise.resolve({ success: true, count: 3 }) : Promise.reject(new Error('500')))
}

function openPanel() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
    logger: { log: () => {}, warn: () => {}, error: () => {} },
  })
  render(<QueryClientProvider client={client}><NotificationBell /></QueryClientProvider>)
  fireEvent.click(screen.getByRole('button', { name: /^Notifications/ }))
}

const more = () => screen.queryByRole('button', { name: /^Show more/ })

beforeEach(() => {
  api.request.mockReset()
})

it('writes the count in the colour that goes with its fill', async () => {
  serverWith(3)
  openPanel()
  const count = await screen.findByText('3')
  expect(count).toHaveClass('bg-primary', 'text-primary-foreground')
  expect(count).not.toHaveClass('text-black')
})

describe('the list', () => {
  it('goes on past the first twenty, keeping the ones on screen, down to the last one', async () => {
    serverWith(45)
    openPanel()
    expect(await screen.findByText('Notice 20')).toBeInTheDocument()
    expect(screen.queryByText('Notice 21')).toBeNull()
    expect(more()).toHaveTextContent('20 of 45 shown')

    fireEvent.click(more() as HTMLElement)
    expect(await screen.findByText('Notice 40')).toBeInTheDocument()
    expect(screen.getByText('Notice 1')).toBeInTheDocument()

    fireEvent.click(more() as HTMLElement)
    expect(await screen.findByText('Notice 45')).toBeInTheDocument()
    expect(more()).toBeNull()
  })

  it('lists a notice once when another arrives between two parts', async () => {
    serverWith(45)
    openPanel()
    expect(await screen.findByText('Notice 20')).toBeInTheDocument()

    // One more at the top: every notice moves down by one, so the next part starts with Notice 20 again.
    serverWith(45, 1)
    fireEvent.click(more() as HTMLElement)
    expect(await screen.findByText('Notice 39')).toBeInTheDocument()
    expect(screen.getAllByText('Notice 20')).toHaveLength(1)
    expect(more()).toHaveTextContent('39 of 46 shown')
  })

  it('has no Show more when everything is on screen', async () => {
    serverWith(20)
    openPanel()
    expect(await screen.findByText('Notice 20')).toBeInTheDocument()
    expect(more()).toBeNull()
  })

  it('says a person is caught up only when the server says there is nothing', async () => {
    serverWith(0)
    openPanel()
    expect(await screen.findByText("You're all caught up.")).toBeInTheDocument()
  })

  it('says the read failed, and lists them once a retry works', async () => {
    listFails()
    openPanel()
    expect(await screen.findByRole('alert')).toHaveTextContent('Notifications did not load')
    expect(screen.queryByText("You're all caught up.")).toBeNull()

    serverWith(2)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('Notice 2')).toBeInTheDocument()
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
  })
})
