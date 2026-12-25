/**
 * PRD-315 2.19, 3.4 and 3.6: the bell's count is written in the colour that goes with its fill; its panel
 * goes on past the first twenty; and a list that did not load says so, never "You're all caught up."
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { NotificationRow } from '@/hooks/use-notifications-api'

const api = vi.hoisted(() => ({ request: vi.fn() }))
const routerPush = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: routerPush }) }))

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
  routerPush.mockReset()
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

function serverWithRows(rows: NotificationRow[]) {
  api.request.mockImplementation((path: string) => {
    if (path === UNREAD) {
      return Promise.resolve({ success: true, count: rows.filter((row) => !row.read_at).length })
    }
    if (path.endsWith('/dismiss') || path.endsWith('/read')) {
      return Promise.resolve({ success: true })
    }
    return Promise.resolve({ success: true, notifications: rows, total: rows.length, limit: 20, offset: 0 })
  })
}

describe('popover clamping and row dismiss controls', () => {
  it('clamps the popover width to the viewport with 8px screen margins', async () => {
    serverWith(1)
    openPanel()
    await screen.findByText('Notice 1')

    const dialog = screen.getByRole('dialog')
    expect(dialog).toHaveClass('w-96', 'max-w-[calc(100vw-1rem)]')
  })

  it('renders sibling native buttons with an always-visible dismiss control', async () => {
    serverWith(1)
    openPanel()
    const title = await screen.findByText('Notice 1')

    const primaryButton = title.closest('button')
    const dismissButton = screen.getByRole('button', { name: 'Dismiss notification' })

    expect(primaryButton).not.toBeNull()
    expect(primaryButton).toHaveAttribute('type', 'button')
    expect(primaryButton).toHaveClass('min-w-0', 'flex-1')
    expect(dismissButton).toHaveAttribute('type', 'button')
    expect(primaryButton?.contains(dismissButton)).toBe(false)
    expect(primaryButton?.parentElement).toBe(dismissButton.parentElement)
    expect(primaryButton?.parentElement).not.toHaveAttribute('role', 'button')

    expect(dismissButton).not.toHaveClass('opacity-0')
    expect(dismissButton).toHaveClass('h-8', 'w-8', 'focus-visible:opacity-100', 'focus-visible:ring-2')
  })

  it('dismisses on Enter and Space without triggering row navigation or mark-read', async () => {
    const user = userEvent.setup()
    const linkedRow: NotificationRow = {
      ...notice(1),
      id: 'n-linked',
      title: 'Workspace spend at 80%',
      link_type: 'spending_limit',
      link_id: null,
    }
    serverWithRows([linkedRow])
    openPanel()
    await screen.findByText('Workspace spend at 80%')

    const dismissButton = screen.getByRole('button', { name: 'Dismiss notification' })
    dismissButton.focus()
    expect(dismissButton).toHaveFocus()

    await user.keyboard('{Enter}')
    await waitFor(() =>
      expect(api.request).toHaveBeenCalledWith('/api/notifications/n-linked/dismiss', { method: 'POST' })
    )
    expect(api.request).not.toHaveBeenCalledWith('/api/notifications/n-linked/read', { method: 'POST' })
    expect(routerPush).not.toHaveBeenCalled()

    api.request.mockClear()
    dismissButton.focus()
    await user.keyboard(' ')
    await waitFor(() =>
      expect(api.request).toHaveBeenCalledWith('/api/notifications/n-linked/dismiss', { method: 'POST' })
    )
    expect(api.request).not.toHaveBeenCalledWith('/api/notifications/n-linked/read', { method: 'POST' })
    expect(routerPush).not.toHaveBeenCalled()
  })

  it('still marks read and navigates when activating the primary row button', async () => {
    const user = userEvent.setup()
    const linkedRow: NotificationRow = {
      ...notice(1),
      id: 'n-nav',
      title: 'Weekly market brief ready',
      link_type: 'spending_limit',
      link_id: null,
    }
    serverWithRows([linkedRow])
    openPanel()
    const title = await screen.findByText('Weekly market brief ready')
    const primaryButton = title.closest('button') as HTMLButtonElement

    primaryButton.focus()
    await user.keyboard('{Enter}')

    await waitFor(() =>
      expect(api.request).toHaveBeenCalledWith('/api/notifications/n-nav/read', { method: 'POST' })
    )
    expect(routerPush).toHaveBeenCalledWith('/settings/limits')
  })
})
