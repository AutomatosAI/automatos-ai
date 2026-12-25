/**
 * PRD-293 US-112, US-407 — Settings → Channels on the section frame, in the list shape:
 * - the list from the two reads: connected channels, the platforms the server can still connect, and a stored
 *   channel on a platform no longer served (said in words, removable); the empty workspace;
 * - a failed read shows the failed card with Retry and no list, and Retry reads again;
 * - a channel, or a platform to connect, opened in place by `?open=`; an unknown `?open=` shows the list;
 * - read-only (D29) draws every value as text and no control;
 * - connect, Start, Test, Disconnect and Remove send today's requests; a refused connect says the server's sentence and
 *   keeps the form; a secret is never drawn; nothing is saved with a section Save, so no Save bar and no leave
 *   question.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { toast } from 'sonner'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), delete: vi.fn() }))
const nav = vi.hoisted(() => ({ search: '', replace: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-a', loading: false, error: null }) }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: nav.replace }),
  usePathname: () => '/settings/channels',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import type { ChannelPlatform, ConnectedChannel } from '@/components/settings/channels/channel-types'
import { ChannelsHeadAction } from '../channels-head-action'
import { ChannelsSection } from '../channels-section'
import { NOTHING_CONNECTED, NOT_FOUND, NO_LONGER_AVAILABLE_TEXT, NO_TEST_YET } from '../copy'

const field = (key: string, label: string) => ({ key, label, placeholder: '' })

/** The shape `GET /api/channels/platforms` answers, one entry per channel driver. */
const SERVED: ChannelPlatform[] = [
  { platform: 'discord', display_name: 'Discord', modes: ['webhook'], default_mode: 'webhook', required_config: [field('bot_token', 'Bot Token')], optional_config: [], connected: false },
  {
    platform: 'slack', display_name: 'Slack', modes: ['webhook'], default_mode: 'webhook',
    required_config: [field('bot_token', 'Bot Token'), field('signing_secret', 'Signing Secret')],
    optional_config: [field('default_channel', 'Default Channel')], connected: false,
  },
  { platform: 'telegram', display_name: 'Telegram', modes: ['webhook', 'polling'], default_mode: 'webhook', required_config: [field('bot_token', 'Bot Token')], optional_config: [], connected: true },
  { platform: 'webhook', display_name: 'Webhook URL', modes: ['webhook'], default_mode: 'webhook', required_config: [field('webhook_url', 'Webhook URL')], optional_config: [], connected: false },
  {
    platform: 'whatsapp', display_name: 'WhatsApp', modes: ['webhook'], default_mode: 'webhook',
    required_config: [field('phone_number_id', 'Phone Number ID'), field('access_token', 'Access Token')],
    optional_config: [field('verify_token', 'Verify Token')], connected: false,
  },
]

const REMOVED_NAMES = ['Google Chat', 'Signal', 'iMessage', 'IRC', 'Matrix', 'LINE']
const STRAY_VALUE = 'value-never-shown'

function stored(id: string, platform: string, extra: Partial<ConnectedChannel> = {}): ConnectedChannel {
  return {
    id, platform, status: 'inactive', state: 'not_connected', connected_as: null, mode: 'webhook',
    webhook_url: null, last_verified: null, last_error: null, last_test: null, used_by: [], message_count: 0,
    last_activity_at: null, created_at: null, set_at: null, set_by_name: null, ...extra,
  }
}

const TELEGRAM = stored('ch-1', 'telegram', {
  status: 'active', state: 'connected', connected_as: '@harbour_bot', message_count: 12,
  webhook_url: 'https://example.test/api/webhooks/ws/key', created_at: '2026-09-03T10:00:00Z',
  last_test: { ok: true, at: '2026-12-05T09:12:00Z' }, used_by: [{ use: 'auto_questions' }],
  set_at: '2026-09-03T10:00:00Z', set_by_name: 'Mara Ilves',
})
const TEAMS = stored('ch-teams', 'teams')

function serve(platforms: unknown, channels: unknown) {
  api.get.mockImplementation((path: string) => {
    const answer = path === '/api/channels/platforms' ? platforms : channels
    return answer instanceof Error ? Promise.reject(answer) : Promise.resolve(answer)
  })
}

function refusal(status: number, message: string): Error {
  return Object.assign(new Error(message), { status })
}

function renderSection({ readOnly = false, open = '' }: { readOnly?: boolean; open?: string } = {}) {
  nav.search = open ? `open=${encodeURIComponent(open)}` : ''
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <div data-testid="head-action"><ChannelsHeadAction isOperator={false} readOnly={readOnly} /></div>
      <ChannelsSection isOperator={false} readOnly={readOnly} />
    </QueryClientProvider>,
  )
}

function frame() {
  return screen.getByTestId('section-frame')
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  nav.replace.mockReset()
  nav.search = ''
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the list (US-112, US-407)', () => {
  it('draws the connected channels, the platforms still to connect and a channel no longer available', async () => {
    serve(SERVED, [TELEGRAM, TEAMS])
    renderSection()

    const row = within(await screen.findByTestId('channel-ch-1'))
    expect(row.getByRole('link', { name: 'Telegram' })).toHaveAttribute('href', '/settings/channels?open=ch-1')
    expect(row.getByText('Connected as @harbour_bot')).toBeInTheDocument()
    expect(row.getByTestId('channel-state')).toHaveTextContent('Connected')
    expect(row.getAllByRole('button').map((b) => b.textContent)).toEqual(['Test', 'Disconnect'])

    const available = within(screen.getByTestId('channels-available'))
    for (const id of ['discord', 'slack', 'webhook', 'whatsapp']) expect(available.getByTestId(`platform-${id}`)).toBeInTheDocument()
    expect(available.queryByTestId('platform-telegram')).not.toBeInTheDocument()
    expect(within(available.getByTestId('platform-slack')).getByRole('link', { name: 'Connect' }))
      .toHaveAttribute('href', '/settings/channels?open=slack')

    const gone = within(screen.getByTestId('unavailable-channel-ch-teams'))
    expect(gone.getByText('MS Teams')).toBeInTheDocument()
    expect(gone.getByText(NO_LONGER_AVAILABLE_TEXT)).toBeInTheDocument()
    expect(gone.getByRole('button', { name: 'Remove' })).toBeInTheDocument()
    for (const name of REMOVED_NAMES) expect(screen.queryByText(name)).not.toBeInTheDocument()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).not.toBeInTheDocument()
  })

  it('reads its side column from the facts: the last Test and what uses the channels', async () => {
    serve(SERVED, [TELEGRAM])
    renderSection()

    expect(within(await screen.findByTestId('channels-last-test')).getByText('Passed')).toBeInTheDocument()
    expect(within(screen.getByTestId('channels-used-by')).getByText('Telegram')).toBeInTheDocument()
    expect(screen.getByTestId('channels-connect-action')).toHaveAttribute('href', '/settings/channels#available')
  })

  it('says nothing is connected on an empty workspace, and offers every served platform', async () => {
    serve(SERVED, [])
    renderSection()

    expect(within(await screen.findByTestId('channels-empty')).getByText(NOTHING_CONNECTED)).toBeInTheDocument()
    expect(within(screen.getByTestId('channels-available')).getAllByTestId(/^platform-/)).toHaveLength(SERVED.length)
    expect(screen.getByText(NO_TEST_YET)).toBeInTheDocument()
    expect(screen.queryByTestId('channels-used-by')).not.toBeInTheDocument()
  })
})

describe('a failed read', () => {
  it('shows the failed card, never an empty list, and Retry reads again', async () => {
    serve(new Error('Internal server error'), [])
    renderSection()

    const failed = await screen.findByTestId('load-failed-card')
    expect(screen.queryByTestId('channels-available')).not.toBeInTheDocument()
    expect(screen.queryByTestId('channels-empty')).not.toBeInTheDocument()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).not.toBeInTheDocument()

    serve(SERVED, [])
    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('channels-available')).toBeInTheDocument()
  })

  it('fails when the platforms answer is not a list, or the stored channels read fails', async () => {
    serve({ platforms: SERVED }, [])
    renderSection()
    expect(await screen.findByTestId('load-failed-card')).toBeInTheDocument()
    cleanup()

    serve(SERVED, new Error('Internal server error'))
    renderSection()
    expect(await screen.findByTestId('load-failed-card')).toBeInTheDocument()
    expect(screen.queryByTestId('channels-available')).not.toBeInTheDocument()
  })
})

describe('opened in place (?open=)', () => {
  it('opens a channel: its head, its secret as Set with when and by whom, its mode, its address and facts', async () => {
    serve(SERVED, [TELEGRAM])
    renderSection({ open: 'ch-1' })

    const opened = within(await screen.findByTestId('channel-open-ch-1'))
    expect(opened.getByRole('heading', { name: 'Telegram' })).toBeInTheDocument()
    expect(opened.getByRole('link', { name: 'Channels' })).toHaveAttribute('href', '/settings/channels')
    const secret = within(opened.getByTestId('channel-secret-bot_token'))
    expect(secret.getByTestId('secret-state')).toHaveTextContent('Set')
    expect(secret.getByTestId('secret-when')).toHaveTextContent('3 September 2026 by Mara Ilves')
    expect(within(opened.getByTestId('channel-mode')).getByTestId('setting-row-value')).toHaveTextContent('Webhook')
    expect(opened.getByText(TELEGRAM.webhook_url as string)).toBeInTheDocument()
    expect(within(screen.getByTestId('channel-facts')).getByText('@harbour_bot')).toBeInTheDocument()
    expect(screen.queryByTestId('channels-available')).not.toBeInTheDocument()
  })

  it('shows the list with a line for an id this workspace does not have', async () => {
    serve(SERVED, [TELEGRAM])
    renderSection({ open: 'no-such-channel' })

    expect(await screen.findByText(NOT_FOUND)).toBeInTheDocument()
    expect(screen.getByTestId('channels-available')).toBeInTheDocument()
  })

  it('opens a platform with no channel as its connect form, its mode a choice where it has two', async () => {
    serve(SERVED, [])
    api.post.mockResolvedValue({ id: 'ch-new', status: 'active', test: { status: 'connected' } })
    renderSection({ open: 'telegram' })

    const form = within(await screen.findByTestId('connect-form'))
    fireEvent.click(form.getByRole('radio', { name: 'Polling' }))
    fireEvent.change(form.getByLabelText('Bot Token'), { target: { value: 'bot-1' } })
    fireEvent.click(form.getByRole('button', { name: 'Connect' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/channels', {
      platform: 'telegram', config: { bot_token: 'bot-1' }, mode: 'polling',
    }))
  })
})

describe('read-only (D29)', () => {
  it('draws the list, an opened channel and a connect form with no control', async () => {
    serve(SERVED, [TELEGRAM, TEAMS])
    const view = renderSection({ readOnly: true })
    await screen.findByTestId('channel-ch-1')
    expect(within(frame()).queryAllByRole('button')).toHaveLength(0)
    expect(screen.queryByTestId('channels-connect-action')).not.toBeInTheDocument()
    view.unmount()

    renderSection({ readOnly: true, open: 'ch-1' })
    await screen.findByTestId('channel-open-ch-1')
    expect(within(frame()).queryAllByRole('button')).toHaveLength(0)
    cleanup()

    const connect = renderSection({ readOnly: true, open: 'slack' })
    await screen.findByTestId('connect-form')
    expect(within(frame()).queryAllByRole('button')).toHaveLength(0)
    expect(connect.container.querySelectorAll('input')).toHaveLength(0)
  })
})

describe("connect, Start, Test, Disconnect and Remove send today's requests", () => {
  it("connects with the server's fields, refuses an empty required one, and opens the new channel", async () => {
    serve(SERVED, [])
    api.post.mockResolvedValue({ id: 'ch-new', status: 'active', test: { status: 'connected' } })
    renderSection({ open: 'slack' })

    const form = within(await screen.findByTestId('connect-form'))
    fireEvent.change(form.getByLabelText('Bot Token'), { target: { value: 'xoxb-1' } })
    fireEvent.click(form.getByRole('button', { name: 'Connect' }))
    expect(api.post).not.toHaveBeenCalled()
    expect(form.getByText('Signing Secret is required')).toBeInTheDocument()

    fireEvent.change(form.getByLabelText('Signing Secret'), { target: { value: 'secret' } })
    fireEvent.click(form.getByRole('button', { name: 'Connect' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/channels', {
      platform: 'slack', config: { bot_token: 'xoxb-1', signing_secret: 'secret' }, mode: 'webhook',
    }))
    await waitFor(() => expect(nav.replace).toHaveBeenCalledWith('/settings/channels?open=ch-new'))
  })

  it("says the server's sentence for a refused connect and keeps what was typed", async () => {
    serve(SERVED, [])
    api.post.mockRejectedValue(refusal(400, 'Missing required config fields for slack: [signing_secret]'))
    renderSection({ open: 'slack' })

    const form = within(await screen.findByTestId('connect-form'))
    fireEvent.change(form.getByLabelText('Bot Token'), { target: { value: 'xoxb-1' } })
    fireEvent.change(form.getByLabelText('Signing Secret'), { target: { value: 'secret' } })
    fireEvent.click(form.getByRole('button', { name: 'Connect' }))

    expect(await form.findByText('Missing required config fields for slack: [signing_secret]')).toBeInTheDocument()
    expect(form.getByLabelText('Bot Token')).toHaveValue('xoxb-1')
    expect(nav.replace).not.toHaveBeenCalled()
  })

  it('tests a channel', async () => {
    serve(SERVED, [TELEGRAM])
    api.post.mockResolvedValue({ status: 'connected', bot_name: '@harbour_bot' })
    renderSection()

    fireEvent.click(within(await screen.findByTestId('channel-ch-1')).getByRole('button', { name: 'Test' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/channels/ch-1/test'))
  })

  it('starts a stopped channel, from the list and from its own page', async () => {
    const stopped = { ...TELEGRAM, status: 'inactive', state: 'not_connected' as const }
    api.post.mockResolvedValue({ status: 'started' })
    for (const [open, testId] of [['', 'channel-ch-1'], ['ch-1', 'channel-open-ch-1']]) {
      api.post.mockClear()
      serve(SERVED, [stopped])
      const view = renderSection({ open })
      fireEvent.click(within(await screen.findByTestId(testId)).getByRole('button', { name: 'Start' }))
      await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/channels/ch-1/start'))
      await waitFor(() => expect(toast.success).toHaveBeenCalledWith('Channel started'))
      vi.mocked(toast.success).mockClear()
      view.unmount()
    }
  })

  it('says why a channel did not start', async () => {
    serve(SERVED, [{ ...TELEGRAM, status: 'inactive', state: 'not_connected' }])
    api.post.mockRejectedValue(refusal(409, 'Add it to Slack first.'))
    renderSection()

    fireEvent.click(within(await screen.findByTestId('channel-ch-1')).getByRole('button', { name: 'Start' }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Add it to Slack first.'))
  })

  it('offers no Start for a channel removed in Slack, or one whose platform is no longer served', async () => {
    const removed = stored('ch-slack', 'slack', { reconnect: true })
    serve(SERVED, [removed, TEAMS])
    const view = renderSection()
    await screen.findByTestId('channel-ch-slack')
    expect(screen.queryByRole('button', { name: 'Start' })).toBeNull()
    view.unmount()

    renderSection({ open: 'ch-teams' })
    await screen.findByTestId('channel-open-ch-teams')
    expect(screen.queryByRole('button', { name: 'Start' })).toBeNull()
  })

  it('disconnects a channel only once asked, and removes one no longer available', async () => {
    serve(SERVED, [TELEGRAM, TEAMS])
    api.delete.mockResolvedValue({ status: 'deleted' })
    renderSection()

    fireEvent.click(within(await screen.findByTestId('channel-ch-1')).getByRole('button', { name: 'Disconnect' }))
    fireEvent.click(within(await screen.findByTestId('remove-channel-dialog')).getByRole('button', { name: 'Cancel' }))
    expect(api.delete).not.toHaveBeenCalled()

    fireEvent.click(within(screen.getByTestId('channel-ch-1')).getByRole('button', { name: 'Disconnect' }))
    fireEvent.click(within(await screen.findByTestId('remove-channel-dialog')).getByRole('button', { name: 'Disconnect' }))
    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/channels/ch-1'))

    await waitFor(() => expect(screen.queryByTestId('remove-channel-dialog')).not.toBeInTheDocument())
    fireEvent.click(within(screen.getByTestId('unavailable-channel-ch-teams')).getByRole('button', { name: 'Remove' }))
    fireEvent.click(within(await screen.findByTestId('remove-channel-dialog')).getByRole('button', { name: 'Remove' }))
    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/channels/ch-teams'))
  })

  it('a refused disconnect keeps the question open and says why in it', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    serve(SERVED, [TELEGRAM])
    api.delete.mockRejectedValue(Object.assign(new Error('Only an owner can disconnect it.'), { status: 403 }))
    renderSection()

    fireEvent.click(within(await screen.findByTestId('channel-ch-1')).getByRole('button', { name: 'Disconnect' }))
    const question = within(await screen.findByTestId('remove-channel-dialog'))
    fireEvent.click(question.getByRole('button', { name: 'Disconnect' }))
    expect(await question.findByRole('alert')).toHaveTextContent('Only an owner can disconnect it.')
    await waitFor(() => expect(question.getByRole('button', { name: 'Disconnect' })).toBeEnabled())
  })
})

describe('secrets and the Save bar', () => {
  it('never draws a secret, even one an answer carried', async () => {
    serve(SERVED, [{ ...TELEGRAM, config: { bot_token: STRAY_VALUE } }])
    const view = renderSection({ open: 'ch-1' })

    await screen.findByTestId('channel-open-ch-1')
    expect(screen.queryByText(new RegExp(STRAY_VALUE))).not.toBeInTheDocument()
    const values = Array.from(view.container.querySelectorAll('input')).map((input) => input.value)
    expect(values).not.toContain(STRAY_VALUE)
  })

  it('draws no Save bar and asks nothing when leaving an opened channel or a typed connect form', async () => {
    serve(SERVED, [TELEGRAM])
    renderSection({ open: 'slack' })

    const form = within(await screen.findByTestId('connect-form'))
    expect(form.getByLabelText('Bot Token')).toHaveAttribute('type', 'password')
    fireEvent.change(form.getByLabelText('Bot Token'), { target: { value: 'xoxb-1' } })
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('link', { name: 'Channels' }))
    expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).not.toBeInTheDocument()
  })
})
