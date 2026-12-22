/**
 * PRD-293 US-113, US-403 — Settings → Notifications on the section frame.
 *
 * - It draws the server's events in the server's groups, each group a card that says, closed, how many of its events
 *   are not set or not delivering.
 * - An event with no stored row says it goes to the bell; a chosen Telegram with no connected channel says it is not
 *   delivering and links to Channels; an outside destination that is not connected cannot be picked for another event.
 * - A failed read shows the failed card with Retry and no form and no Save; Retry reads again.
 * - Save sends every changed event in one PUT, each with its phone push rows kept; a refused save says the server's
 *   sentence and keeps the choice; Discard puts it back; leaving with a choice unsaved asks.
 * - An event for the whole workspace carries the chip; for someone who is not an owner or admin it is a locked row,
 *   its choice as text, saying who can change it; an owner or admin changes it as any other row.
 * - Read-only, every row is text, with no picker, no switch and no Save.
 * - It holds "Pause suggestions", and the side column says which destinations deliver.
 *
 * The routes are a small fake (`answerFor`); Radix Select is stubbed with plain options so its items can be read and
 * picked in jsdom.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const requestMock = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({
  apiClient: { request: (...args: unknown[]) => requestMock(...args), put: vi.fn() },
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'viewer', settings: {} } }),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/notifications',
}))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/ui/select', async () => {
  const React = await import('react')
  const Choose = React.createContext<(value: string) => void>(() => undefined)
  interface Children {
    readonly children?: ReactNode
  }
  interface Root extends Children {
    readonly value: string
    readonly onValueChange: (value: string) => void
  }
  return {
    Select: ({ value, onValueChange, children }: Root) => (
      <Choose.Provider value={onValueChange}>
        <div data-testid="picker" data-value={value}>{children}</div>
      </Choose.Provider>
    ),
    SelectTrigger: ({ children }: Children) => <div>{children}</div>,
    SelectValue: () => null,
    SelectContent: ({ children }: Children) => <div>{children}</div>,
    SelectItem: ({ value, disabled, children }: Children & { value: string; disabled?: boolean }) => {
      const choose = React.useContext(Choose)
      return (
        <button type="button" role="option" aria-selected={false} aria-disabled={disabled ? 'true' : 'false'}
          onClick={() => (disabled ? undefined : choose(value))}>
          {children}
        </button>
      )
    },
  }
})

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { FOR_THE_WORKSPACE, MANAGER_CHANGES_IT, NOT_SET_LINE, PAUSE_LABEL, notDeliveringLine } from '../copy'
import { NotificationsSection } from '../notifications-section'

const PREFERENCES_PATH = '/api/notification-preferences'
const EVENTS_PATH = '/api/notification-preferences/events'
const ME_PATH = '/api/proactive/me'
const REFUSED = 'Only an owner or admin can change where events for the whole workspace go. Nothing was saved.'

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

interface World {
  canChangeWorkspace: boolean
  failEvents: boolean
  put: () => Promise<unknown>
}

const world: World = { canChangeWorkspace: true, failEvents: false, put: async () => ({ success: true, updated_count: 2 }) }

function answer(path: string, options?: { method?: string }): Promise<unknown> {
  if (options?.method === 'PUT') return world.put()
  if (path === PREFERENCES_PATH) return Promise.resolve(PREFERENCES)
  if (path === EVENTS_PATH) {
    if (world.failEvents) return Promise.reject(new Error('offline'))
    return Promise.resolve({ ...EVENTS, can_change_workspace: world.canChangeWorkspace })
  }
  if (path === ME_PATH) return Promise.resolve({ paused: false, effective_mode: 'live' })
  return Promise.reject(new Error(`unexpected read of ${path}`))
}

function renderSection(readOnly = false, extra: ReactNode = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <NotificationsSection isOperator={false} readOnly={readOnly} />
      {extra}
    </QueryClientProvider>,
  )
}

/** Opens every card, then the event's row. */
async function eventRow(eventType: string) {
  const row = await screen.findByTestId(`notification-pref-${eventType}`)
  const openAll = screen.queryByRole('button', { name: 'Open all' })
  if (openAll) fireEvent.click(openAll)
  return within(row)
}

const puts = () => requestMock.mock.calls.filter(([, options]) => options?.method === 'PUT')
const saveBar = () => screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)

/** Presses Save and waits for its one PUT. */
async function pressSave() {
  await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
  await waitFor(() => expect(puts()).toHaveLength(1))
}

beforeEach(() => {
  window.localStorage.clear()
  requestMock.mockReset()
  requestMock.mockImplementation(answer)
  world.canChangeWorkspace = true
  world.failEvents = false
  world.put = async () => ({ success: true, updated_count: 2 })
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Notifications, read', () => {
  it('draws the server’s events in the server’s groups, each closed card saying what it holds', async () => {
    renderSection()

    const tasks = await screen.findByTestId('notification-group-tasks')
    expect(within(tasks).getByText('Tasks and approvals')).toBeInTheDocument()
    expect(within(tasks).getByTestId('card-summary')).toHaveTextContent('2 events, 2 not set')
    expect(within(screen.getByTestId('notification-group-auto')).getByTestId('card-summary'))
      .toHaveTextContent('1 event, 1 not delivering')
    expect(screen.getAllByTestId(/^notification-pref-/)).toHaveLength(3)
    expect(saveBar()).toBeNull()
  })

  it('comes back with its groups as they were left (PRD-315 1.10)', async () => {
    const opened = async (group: string) => within(await screen.findByTestId(`notification-group-${group}`)).getAllByRole('button')[0]
    const { unmount } = renderSection()
    fireEvent.click(await opened('tasks'))
    unmount()
    renderSection()
    expect(await opened('tasks')).toHaveAttribute('aria-expanded', 'true')
    expect(await opened('auto')).toHaveAttribute('aria-expanded', 'false')
  })

  it('an event with no row says it goes to the bell; a push row alone does not count as one', async () => {
    renderSection()

    expect((await eventRow('task_complete')).getByText(NOT_SET_LINE)).toBeInTheDocument()
    expect((await eventRow('approval_pending')).getByText(NOT_SET_LINE)).toBeInTheDocument()
    expect((await eventRow('heartbeat_complete')).queryByText(NOT_SET_LINE)).toBeNull()
  })

  it('a chosen Telegram with no connected channel says it is not delivering and links to Channels', async () => {
    renderSection()

    const heartbeat = await eventRow('heartbeat_complete')
    expect(heartbeat.getByRole('status')).toHaveTextContent(notDeliveringLine('Telegram'))
    expect(heartbeat.getByRole('link', { name: 'Connect one in Channels' })).toHaveAttribute('href', '/settings/channels')
    expect(heartbeat.getByRole('option', { name: 'Telegram (not connected)' })).toHaveAttribute('aria-disabled', 'false')
    const task = await eventRow('task_complete')
    expect(task.queryByRole('status')).toBeNull()
    expect(task.getByRole('option', { name: 'Telegram (not connected)' })).toHaveAttribute('aria-disabled', 'true')
    expect(task.getByRole('option', { name: 'Slack' })).toHaveAttribute('aria-disabled', 'false')
  })

  it('says in the side column which destinations deliver here', async () => {
    renderSection()

    const facts = await screen.findByTestId('notification-destinations')
    expect(within(facts).getByTestId('destination-telegram')).toHaveTextContent('Not connected')
    expect(within(facts).getByTestId('destination-slack')).toHaveTextContent('Connected')
    expect(within(facts).queryByTestId('destination-in_app')).toBeNull()
  })

  it('shows the failed card with Retry and no form when a read fails; Retry reads again', async () => {
    world.failEvents = true
    renderSection()

    expect(await screen.findByText('Notifications did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('notification-pref-task_complete')).toBeNull()
    expect(saveBar()).toBeNull()
    world.failEvents = false
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('notification-pref-task_complete')).toBeInTheDocument()
  })

  it('read-only, draws every choice as text, with no picker, no switch and no Save', async () => {
    renderSection(true)

    expect((await eventRow('heartbeat_complete')).getByTestId('setting-row-value')).toHaveTextContent('Telegram')
    expect((await eventRow('task_complete')).getByTestId('setting-row-value')).toHaveTextContent('In-app')
    expect(screen.queryAllByTestId('picker')).toHaveLength(0)
    expect(screen.queryAllByRole('switch')).toHaveLength(0)
    expect(saveBar()).toBeNull()
  })
})

describe('Settings → Notifications, Save', () => {
  it('sends every changed event in one PUT, each with its push rows kept, then the bar goes', async () => {
    renderSection()
    fireEvent.click((await eventRow('approval_pending')).getByRole('option', { name: 'Slack' }))
    fireEvent.click((await eventRow('heartbeat_complete')).getByRole('switch', { name: 'Heartbeat complete enabled' }))
    expect(saveBar()).toHaveTextContent('on Tasks and approvals and Auto and agents')
    expect(puts()).toHaveLength(0)

    await pressSave()

    expect(puts()).toHaveLength(1)
    expect(puts()[0][0]).toBe(PREFERENCES_PATH)
    expect(JSON.parse(puts()[0][1].body)).toEqual({
      preferences: [
        PUSH_ROW,
        { event_type: 'approval_pending', destination: 'slack', enabled: true, channel_connection_id: null },
        { event_type: 'heartbeat_complete', destination: 'telegram', enabled: false, channel_connection_id: null },
      ],
    })
    await waitFor(() => expect(saveBar()).toBeNull())
  })

  it('a choice that puts back what is saved is no change', async () => {
    renderSection()
    const task = await eventRow('task_complete')
    fireEvent.click(task.getByRole('option', { name: 'Slack' }))
    expect(within(screen.getByTestId('notification-group-tasks')).getByTestId('unsaved-chip')).toBeInTheDocument()
    fireEvent.click(task.getByRole('option', { name: 'In-app' }))
    expect(saveBar()).toBeNull()
  })

  it('a refused save says the server’s sentence and keeps the choice', async () => {
    world.put = () => Promise.reject(Object.assign(new Error(REFUSED), { status: 403 }))
    renderSection()
    fireEvent.click((await eventRow('task_complete')).getByRole('option', { name: 'Slack' }))

    await pressSave()

    expect(await within(saveBar() as HTMLElement).findByRole('alert')).toHaveTextContent(
      'The list of events was not saved: Only an owner or admin can change where events for the whole workspace go',
    )
    expect(screen.getAllByTestId('picker')[0]).toHaveAttribute('data-value', 'slack')
  })

  it('Discard puts every event back', async () => {
    renderSection()
    fireEvent.click((await eventRow('task_complete')).getByRole('option', { name: 'Slack' }))
    fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Discard' }))
    expect(saveBar()).toBeNull()
    expect(screen.getAllByTestId('picker')[0]).toHaveAttribute('data-value', 'in_app')
  })

  it('asks before leaving the section with a choice unsaved', async () => {
    renderSection(false, <a href="/settings/profile">Profile</a>)
    fireEvent.click((await eventRow('task_complete')).getByRole('option', { name: 'Slack' }))
    fireEvent.click(screen.getByText('Profile'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Notifications has unsaved changes on Tasks and approvals. Save them before you leave?'))
      .toBeInTheDocument()
  })
})

describe('an event for the whole workspace', () => {
  it('is a locked row for someone who is not an owner or admin, saying who can change it', async () => {
    world.canChangeWorkspace = false
    renderSection()

    const heartbeat = await eventRow('heartbeat_complete')
    expect(heartbeat.getByText(FOR_THE_WORKSPACE)).toBeInTheDocument()
    expect(heartbeat.getByTestId('setting-row-locked')).toHaveTextContent(MANAGER_CHANGES_IT)
    expect(heartbeat.getByTestId('setting-row-value')).toHaveTextContent('Telegram')
    expect(heartbeat.queryByRole('switch')).toBeNull()
    expect(heartbeat.queryByRole('option')).toBeNull()

    const approval = await eventRow('approval_pending')
    expect(approval.queryByText(FOR_THE_WORKSPACE)).toBeNull()
    expect(approval.queryByTestId('setting-row-locked')).toBeNull()
    fireEvent.click(approval.getByRole('option', { name: 'Slack' }))
    await pressSave()
    expect(JSON.parse(puts()[0][1].body).preferences.map((row: { event_type: string }) => row.event_type))
      .toEqual(['approval_pending', 'approval_pending'])
  })

  it('an owner or admin sees the chip without the lock and changes it as any other row', async () => {
    renderSection()

    const heartbeat = await eventRow('heartbeat_complete')
    expect(heartbeat.getByText(FOR_THE_WORKSPACE)).toBeInTheDocument()
    expect(heartbeat.queryByText(MANAGER_CHANGES_IT)).toBeNull()
    fireEvent.click(heartbeat.getByRole('option', { name: 'Slack' }))
    await pressSave()

    expect(JSON.parse(puts()[0][1].body)).toEqual({
      preferences: [{ event_type: 'heartbeat_complete', destination: 'slack', enabled: true, channel_connection_id: null }],
    })
  })
})

describe('Pause suggestions', () => {
  it('is on this section', async () => {
    renderSection()

    expect(await screen.findByRole('switch', { name: PAUSE_LABEL })).toBeInTheDocument()
  })
})

describe('Settings → Notifications, choosing while a save is out', () => {
  it('keeps a choice made during the save, unsaved, and clears only what was sent', async () => {
    let finish: () => void = () => undefined
    world.put = () => new Promise((resolve) => { finish = () => resolve({ success: true, updated_count: 1 }) })
    renderSection()
    fireEvent.click((await eventRow('task_complete')).getByRole('option', { name: 'Slack' }))
    await pressSave()
    fireEvent.click((await eventRow('approval_pending')).getByRole('option', { name: 'Slack' }))
    await act(async () => { finish() })
    expect(JSON.parse(puts()[0][1].body).preferences).not.toContainEqual(expect.objectContaining({ event_type: 'approval_pending', destination: 'slack' }))
    expect((await eventRow('approval_pending')).getByTestId('picker')).toHaveAttribute('data-value', 'slack')
    expect(saveBar()).toHaveTextContent('on Tasks and approvals')
  })
})
