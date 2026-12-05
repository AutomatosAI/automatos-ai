/**
 * PRD-293 US-113 — Settings → Notifications (`NotificationsSettingsTab`).
 *
 * - It draws the server's events in the server's groups, not a list of its own.
 * - An event with no stored row says it goes to the bell; a chosen Telegram with no connected channel says it is not
 *   delivering; an outside destination that is not connected cannot be picked for another event.
 * - A change PUTs that one event's rows, the phone's push switch for it kept.
 * - An event for the whole workspace says so; for someone who is not an owner or admin it is read-only and says who
 *   can change it, and nothing is saved; an owner or admin changes it as any other row.
 * - It holds "Pause suggestions".
 *
 * The routes are a small fake (`answerFor`); Radix Select is stubbed with plain options so its items can be read and
 * picked in jsdom.
 */
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const requestMock = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({
  apiClient: { request: (...args: unknown[]) => requestMock(...args), put: vi.fn() },
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'viewer', settings: {} } }),
}))
vi.mock('@/components/ui/select', async () => {
  const React = await import('react')
  interface Picker {
    readonly choose: (value: string) => void
    readonly locked: boolean
  }
  const Choose = React.createContext<Picker>({ choose: () => undefined, locked: false })
  interface Children {
    readonly children?: ReactNode
  }
  interface Root extends Children {
    readonly value: string
    readonly disabled?: boolean
    readonly onValueChange: (value: string) => void
  }
  return {
    // A disabled Select, as Radix's, offers nothing to pick.
    Select: ({ value, disabled, onValueChange, children }: Root) => (
      <Choose.Provider value={{ choose: onValueChange, locked: disabled === true }}>
        <div data-value={value}>{children}</div>
      </Choose.Provider>
    ),
    SelectTrigger: ({ children }: Children) => <div>{children}</div>,
    SelectValue: () => null,
    SelectContent: ({ children }: Children) => <div>{children}</div>,
    SelectItem: ({ value, disabled, children }: Children & { value: string; disabled?: boolean }) => {
      const { choose, locked } = React.useContext(Choose)
      const off = locked || disabled === true
      return (
        <button
          type="button"
          role="option"
          aria-selected={false}
          aria-disabled={off ? 'true' : 'false'}
          onClick={() => (off ? undefined : choose(value))}
        >
          {children}
        </button>
      )
    },
  }
})

import { NotificationsSettingsTab } from '../../NotificationsSettingsTab'
import { FOR_THE_WORKSPACE, MANAGER_CHANGES_IT, NOT_SET_LINE, PAUSE_LABEL, notDeliveringLine } from '../copy'

const PREFERENCES_PATH = '/api/notification-preferences'
const EVENTS_PATH = '/api/notification-preferences/events'
const ME_PATH = '/api/proactive/me'

const EVENTS = {
  success: true,
  groups: [
    {
      id: 'tasks',
      label: 'Tasks and approvals',
      events: [
        { event_type: 'task_complete', label: 'Task complete', description: 'A task was marked complete.', scope: 'workspace' },
        { event_type: 'approval_pending', label: 'Approval needed', description: 'An agent waits for an approval.', scope: 'person' },
      ],
    },
    {
      id: 'auto',
      label: 'Auto and agents',
      events: [
        { event_type: 'heartbeat_complete', label: 'Heartbeat complete', description: 'Heartbeat reports go here.', scope: 'workspace' },
      ],
    },
  ],
  destinations: [
    { value: 'in_app', label: 'In-app', outside: false, connected: true },
    { value: 'telegram', label: 'Telegram', outside: true, connected: false },
    { value: 'slack', label: 'Slack', outside: true, connected: true },
    { value: 'webhook', label: 'Webhook', outside: true, connected: false },
    { value: 'silent', label: 'Silent', outside: false, connected: true },
  ],
}

const PUSH_ROW = { event_type: 'approval_pending', destination: 'push', enabled: false, channel_connection_id: null }
const PREFERENCES = {
  success: true,
  preferences: [
    { event_type: 'heartbeat_complete', destination: 'telegram', enabled: true, channel_connection_id: null },
    PUSH_ROW,
  ],
  push_types: {},
}

/** The routes, for a caller who may (an owner or admin) or may not change the workspace's events. */
function answerFor(canChangeWorkspace: boolean) {
  return (path: string, options?: { method?: string }) => {
    if (options?.method === 'PUT') return Promise.resolve({ success: true, updated_count: 2 })
    if (path === PREFERENCES_PATH) return Promise.resolve(PREFERENCES)
    if (path === EVENTS_PATH) return Promise.resolve({ ...EVENTS, can_change_workspace: canChangeWorkspace })
    if (path === ME_PATH) return Promise.resolve({ paused: false, effective_mode: 'live' })
    return Promise.reject(new Error(`unexpected read of ${path}`))
  }
}

function renderTab(canChangeWorkspace = true) {
  requestMock.mockImplementation(answerFor(canChangeWorkspace))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <NotificationsSettingsTab />
    </QueryClientProvider>,
  )
}

const eventRow = (eventType: string) => screen.findByTestId(`notification-pref-${eventType}`)

const puts = () => requestMock.mock.calls.filter(([, options]) => options?.method === 'PUT')

beforeEach(() => {
  requestMock.mockReset()
})

describe('the events', () => {
  it('are the server’s, drawn in the server’s groups', async () => {
    renderTab()

    const tasks = await screen.findByRole('region', { name: 'Tasks and approvals' })
    expect(within(tasks).getByText('Task complete')).toBeInTheDocument()
    expect(within(tasks).getByText('Approval needed')).toBeInTheDocument()
    const auto = screen.getByRole('region', { name: 'Auto and agents' })
    expect(within(auto).getByText('Heartbeat complete')).toBeInTheDocument()
    expect(screen.getAllByTestId(/^notification-pref-/)).toHaveLength(3)
  })

  it('an event with no row says it goes to the bell; a push row alone does not count as one', async () => {
    renderTab()

    expect(within(await eventRow('task_complete')).getByText(NOT_SET_LINE)).toBeInTheDocument()
    expect(within(await eventRow('approval_pending')).getByText(NOT_SET_LINE)).toBeInTheDocument()
    expect(within(await eventRow('heartbeat_complete')).queryByText(NOT_SET_LINE)).not.toBeInTheDocument()
  })

  it('a chosen Telegram with no connected channel says it is not delivering', async () => {
    renderTab()

    const heartbeat = await eventRow('heartbeat_complete')
    expect(within(heartbeat).getByRole('status')).toHaveTextContent(notDeliveringLine('Telegram'))
    expect(within(heartbeat).getByRole('option', { name: 'Telegram (not connected)' })).toHaveAttribute('aria-disabled', 'false')
    const task = await eventRow('task_complete')
    expect(within(task).queryByRole('status')).not.toBeInTheDocument()
    expect(within(task).getByRole('option', { name: 'Telegram (not connected)' })).toHaveAttribute('aria-disabled', 'true')
    expect(within(task).getByRole('option', { name: 'Slack' })).toHaveAttribute('aria-disabled', 'false')
  })
})

describe('a change', () => {
  it('PUTs that one event’s rows, its push switch kept', async () => {
    renderTab()

    fireEvent.click(within(await eventRow('approval_pending')).getByRole('option', { name: 'Slack' }))

    await waitFor(() =>
      expect(requestMock).toHaveBeenCalledWith(PREFERENCES_PATH, expect.objectContaining({ method: 'PUT' })),
    )
    const put = requestMock.mock.calls.find(([, options]) => options?.method === 'PUT')
    expect(JSON.parse(put?.[1].body)).toEqual({
      preferences: [
        PUSH_ROW,
        { event_type: 'approval_pending', destination: 'slack', enabled: true, channel_connection_id: null },
      ],
    })
  })
})

describe('an event for the whole workspace', () => {
  it('is read-only for someone who is not an owner or admin, and says who can change it', async () => {
    renderTab(false)

    const heartbeat = await eventRow('heartbeat_complete')
    expect(within(heartbeat).getByText(`${FOR_THE_WORKSPACE} ${MANAGER_CHANGES_IT}`)).toBeInTheDocument()
    expect(within(heartbeat).getByRole('switch', { name: 'Heartbeat complete enabled' })).toBeDisabled()
    expect(within(heartbeat).getByRole('option', { name: 'Slack' })).toHaveAttribute('aria-disabled', 'true')
    const approval = await eventRow('approval_pending')
    expect(within(approval).queryByText(FOR_THE_WORKSPACE, { exact: false })).not.toBeInTheDocument()
    expect(within(approval).getByRole('switch', { name: 'Approval needed enabled' })).toBeEnabled()

    fireEvent.click(within(heartbeat).getByRole('option', { name: 'Slack' }))
    fireEvent.click(within(heartbeat).getByRole('switch', { name: 'Heartbeat complete enabled' }))
    fireEvent.click(within(approval).getByRole('option', { name: 'Slack' }))

    // Only the person's own event is saved.
    await waitFor(() => expect(puts()).toHaveLength(1))
    expect(JSON.parse(puts()[0][1].body).preferences.map((row: { event_type: string }) => row.event_type)).toEqual([
      'approval_pending',
      'approval_pending',
    ])
  })

  it('an owner or admin sees the words without the line and changes it as any other row', async () => {
    renderTab(true)

    const heartbeat = await eventRow('heartbeat_complete')
    expect(within(heartbeat).getByText(FOR_THE_WORKSPACE)).toBeInTheDocument()
    expect(within(heartbeat).queryByText(MANAGER_CHANGES_IT, { exact: false })).not.toBeInTheDocument()
    expect(within(heartbeat).getByRole('switch', { name: 'Heartbeat complete enabled' })).toBeEnabled()

    fireEvent.click(within(heartbeat).getByRole('option', { name: 'Slack' }))

    await waitFor(() => expect(puts()).toHaveLength(1))
    expect(JSON.parse(puts()[0][1].body)).toEqual({
      preferences: [{ event_type: 'heartbeat_complete', destination: 'slack', enabled: true, channel_connection_id: null }],
    })
  })
})

describe('Pause suggestions', () => {
  it('is on this page', async () => {
    renderTab()

    expect(await screen.findByRole('switch', { name: PAUSE_LABEL })).toBeInTheDocument()
  })
})
