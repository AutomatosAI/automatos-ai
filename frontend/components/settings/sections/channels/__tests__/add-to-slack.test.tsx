/**
 * PRD-314: Add to Slack on Settings, Channels. It is offered only where the server says so (`one_click`) and to a
 * person who may change the section; it sends the browser to Slack's address; a channel removed in Slack says so
 * and offers it again; Cancel in Slack leaves a note; an unconfirmed disconnect keeps the server's words up.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), delete: vi.fn() }))
const nav = vi.hoisted(() => ({ search: '' }))
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: toasts }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-a', loading: false, error: null }) }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/channels',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
vi.mock('@/lib/theme-host/api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/theme-host/api')>()),
  useStepUp: <T,>(action: T): T => action,
}))

import type { ChannelPlatform, ConnectedChannel } from '@/components/settings/channels/channel-types'
import { removedInSlack } from '../channel-platforms'
import { ChannelsSection } from '../channels-section'
import { ADD_TO_SLACK, CANCELLED_NOTE, REMOVED_IN_SLACK, SLACK_APP_VALUE, SLACK_START_PATH } from '../slack-connect'

const AUTHORIZE = 'https://slack.com/oauth/v2/authorize?state=state-1'
const NOTICE = 'Slack is disconnected here, but Slack did not confirm it.'

function slackPlatform(oneClick: boolean): ChannelPlatform {
  return {
    platform: 'slack', display_name: 'Slack', modes: ['webhook'], default_mode: 'webhook',
    required_config: [{ key: 'bot_token', label: 'Bot Token', placeholder: '' }], optional_config: [],
    connected: false, one_click: oneClick,
  }
}

function slackChannel(extra: Partial<ConnectedChannel> = {}): ConnectedChannel {
  return {
    id: 'ch-9', platform: 'slack', status: 'active', state: 'connected', connected_as: 'Example Bakery', mode: 'webhook',
    webhook_url: null, last_verified: null, last_error: null, last_test: null, used_by: [], message_count: 0,
    last_activity_at: null, created_at: null, set_at: null, set_by_name: null, shared_app: true, reconnect: false, ...extra,
  }
}

function renderSection(platform: ChannelPlatform, channels: ConnectedChannel[], { search = '', readOnly = false } = {}) {
  nav.search = search
  api.get.mockImplementation((path: string) => Promise.resolve(path === '/api/channels/platforms' ? [platform] : channels))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}><ChannelsSection isOperator={false} readOnly={readOnly} /></QueryClientProvider>,
  )
}

beforeEach(() => {
  for (const fn of [...Object.values(api), ...Object.values(toasts)]) fn.mockReset()
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('the button', () => {
  it('is beside Connect where the server offers it, and sends the browser to Slack', async () => {
    const assign = vi.fn()
    vi.stubGlobal('location', { ...window.location, assign })
    api.post.mockResolvedValue({ authorize_url: AUTHORIZE })
    renderSection(slackPlatform(true), [])

    const row = within(await screen.findByTestId('platform-slack'))
    expect(row.getByRole('link', { name: 'Connect' })).toBeInTheDocument()
    fireEvent.click(row.getByRole('button', { name: ADD_TO_SLACK }))

    await waitFor(() => expect(assign).toHaveBeenCalledWith(AUTHORIZE))
    expect(api.post).toHaveBeenCalledWith(SLACK_START_PATH)
  })

  it('is above the form for a pasted token, which stays', async () => {
    renderSection(slackPlatform(true), [], { search: 'open=slack' })

    expect(within(await screen.findByTestId('add-to-slack-card')).getByRole('button', { name: ADD_TO_SLACK })).toBeInTheDocument()
    expect(screen.getByText('Bot Token')).toBeInTheDocument()
  })

  it.each([['the server does not offer it', false, false], ['the person may only read', true, true]])(
    'is not shown when %s', async (_why, oneClick, readOnly) => {
      renderSection(slackPlatform(oneClick), [], { readOnly })
      await screen.findByTestId('platform-slack')
      expect(screen.queryByRole('button', { name: ADD_TO_SLACK })).not.toBeInTheDocument()
    },
  )

  it("says the server's sentence when it cannot start", async () => {
    const said = 'Slack only returns to an https address.'
    api.post.mockRejectedValue(Object.assign(new Error(said), { status: 409, body: { detail: said } }))
    renderSection(slackPlatform(true), [])

    fireEvent.click(await screen.findByRole('button', { name: ADD_TO_SLACK }))
    expect(await screen.findByRole('alert')).toHaveTextContent(said)
    expect(screen.getByRole('button', { name: ADD_TO_SLACK })).toBeEnabled()
  })
})

describe('a channel connected with it', () => {
  it('names the Slack workspace and shows no pasted credentials', async () => {
    renderSection(slackPlatform(true), [slackChannel()], { search: 'open=ch-9' })

    expect(await screen.findByText(SLACK_APP_VALUE)).toBeInTheDocument()
    expect(screen.queryByTestId('channel-secret-bot_token')).not.toBeInTheDocument()
  })

  it('says it was removed in Slack and offers Add to Slack in place of Test', async () => {
    renderSection(slackPlatform(true), [slackChannel({ status: 'inactive', state: 'not_connected', reconnect: true })])

    const row = within(await screen.findByTestId('channel-ch-9'))
    expect(row.getByText(REMOVED_IN_SLACK)).toBeInTheDocument()
    expect(row.getByRole('button', { name: ADD_TO_SLACK })).toBeInTheDocument()
    expect(row.queryByRole('button', { name: 'Test' })).not.toBeInTheDocument()
  })

  it('keeps Test beside Add to Slack after a failed check, which may only be Slack not answering', async () => {
    renderSection(slackPlatform(true), [slackChannel({ status: 'error', state: 'error', reconnect: true })])

    const row = within(await screen.findByTestId('channel-ch-9'))
    expect(row.getByRole('button', { name: ADD_TO_SLACK })).toBeInTheDocument()
    expect(row.getByRole('button', { name: 'Test' })).toBeInTheDocument()
  })

  it('keeps what is left to do in Slack on screen when Slack did not confirm the disconnect', async () => {
    api.delete.mockResolvedValue({ status: 'deleted', notice: NOTICE })
    renderSection(slackPlatform(true), [slackChannel()])

    fireEvent.click(within(await screen.findByTestId('channel-ch-9')).getByRole('button', { name: 'Disconnect' }))
    fireEvent.click(within(await screen.findByTestId('remove-channel-dialog')).getByRole('button', { name: 'Disconnect' }))
    await waitFor(() => expect(toasts.warning).toHaveBeenCalledWith(NOTICE, expect.objectContaining({ duration: Infinity })))
  })
})

it('says nothing was saved after Cancel in Slack', async () => {
  renderSection(slackPlatform(true), [], { search: 'slack=cancelled' })
  expect(await screen.findByTestId('slack-cancelled')).toHaveTextContent(CANCELLED_NOTE)
})

describe('removedInSlack', () => {
  it('answers false, not undefined, for a channel that says nothing about reconnecting', () => {
    expect(removedInSlack({ state: 'not_connected' } as ConnectedChannel)).toBe(false)
  })
})
