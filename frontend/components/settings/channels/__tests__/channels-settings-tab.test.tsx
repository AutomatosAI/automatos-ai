/**
 * PRD-293 US-112: Settings → Channels draws one card per platform the server serves, shows a
 * stored channel whose platform is no longer served (said in words, removable), and shows a
 * failed state, never an empty screen, when a read fails.
 */
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), delete: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-a', loading: false, error: null }) }))

import { CHANNELS_LOAD_FAILED_TEXT, ChannelsSettingsTab } from '../../ChannelsSettingsTab'
import { NO_LONGER_AVAILABLE_TEXT } from '../channel-platforms'
import type { ChannelPlatform, ConnectedChannel } from '../channel-types'

const field = (key: string, label: string) => ({ key, label, placeholder: '' })

/** The shape `GET /api/channels/platforms` answers, one entry per channel driver. */
const SERVED: ChannelPlatform[] = [
  { platform: 'discord', display_name: 'Discord', modes: ['webhook'], default_mode: 'webhook', required_config: [field('bot_token', 'Bot Token')], optional_config: [], connected: false },
  {
    platform: 'slack', display_name: 'Slack', modes: ['webhook'], default_mode: 'webhook',
    required_config: [field('bot_token', 'Bot Token'), field('signing_secret', 'Signing Secret')],
    optional_config: [field('default_channel', 'Default Channel')], connected: false,
  },
  { platform: 'telegram', display_name: 'Telegram', modes: ['webhook', 'polling'], default_mode: 'webhook', required_config: [field('bot_token', 'Bot Token')], optional_config: [], connected: false },
  { platform: 'webhook', display_name: 'Webhook URL', modes: ['webhook'], default_mode: 'webhook', required_config: [field('webhook_url', 'Webhook URL')], optional_config: [], connected: false },
  {
    platform: 'whatsapp', display_name: 'WhatsApp', modes: ['webhook'], default_mode: 'webhook',
    required_config: [field('phone_number_id', 'Phone Number ID'), field('access_token', 'Access Token')],
    optional_config: [field('verify_token', 'Verify Token')], connected: false,
  },
]

const REMOVED_NAMES = ['MS Teams', 'Google Chat', 'Signal', 'iMessage', 'IRC', 'Matrix', 'LINE']

function stored(id: string, platform: string): ConnectedChannel {
  return {
    id, platform, status: 'inactive', state: 'not_connected', connected_as: null, mode: 'webhook',
    webhook_url: null, last_verified: null, last_error: null, last_test: null, used_by: [], message_count: 0,
    last_activity_at: null, created_at: null, set_at: null, set_by_name: null,
  }
}

function serve(platforms: unknown, channels: unknown) {
  api.get.mockImplementation((path: string) => {
    const answer = path === '/api/channels/platforms' ? platforms : channels
    return answer instanceof Error ? Promise.reject(answer) : Promise.resolve(answer)
  })
}

function renderTab() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ChannelsSettingsTab />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Channels (PRD-293 US-112)', () => {
  it('draws one card per served platform and none of the removed ones', async () => {
    serve(SERVED, [])
    renderTab()

    await screen.findByTestId('channel-card-webhook')
    expect(screen.getAllByTestId(/^channel-card-/)).toHaveLength(SERVED.length)
    for (const { platform } of SERVED) expect(screen.getByTestId(`channel-card-${platform}`)).toBeInTheDocument()
    for (const name of REMOVED_NAMES) expect(screen.queryByText(name)).not.toBeInTheDocument()
  })

  it("draws each card's fields from the server, the optional ones apart", async () => {
    serve(SERVED, [])
    renderTab()

    const slack = within(await screen.findByTestId('channel-card-slack'))
    expect(slack.getByLabelText('Bot Token')).toBeInTheDocument()
    expect(slack.getByLabelText('Signing Secret')).toBeInTheDocument()
    expect(slack.getByLabelText('Default Channel')).toBeInTheDocument()
    expect(slack.getByText('Optional')).toBeInTheDocument()
    expect(slack.queryByLabelText(/App Token/)).not.toBeInTheDocument()
    expect(within(screen.getByTestId('channel-card-webhook')).getByLabelText('Webhook URL')).toBeInTheDocument()
  })

  it("connects with the server's fields and refuses an empty required one", async () => {
    serve(SERVED, [])
    api.post.mockResolvedValue({ id: 'ch-1', status: 'active', test: { status: 'connected' } })
    renderTab()

    const slack = within(await screen.findByTestId('channel-card-slack'))
    fireEvent.change(slack.getByLabelText('Bot Token'), { target: { value: 'xoxb-1' } })
    fireEvent.click(slack.getByRole('button', { name: /Connect/ }))
    expect(api.post).not.toHaveBeenCalled()

    fireEvent.change(slack.getByLabelText('Signing Secret'), { target: { value: 'secret' } })
    fireEvent.click(slack.getByRole('button', { name: /Connect/ }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/channels', {
      platform: 'slack', config: { bot_token: 'xoxb-1', signing_secret: 'secret' }, mode: 'webhook',
    }))
  })

  it('shows a stored channel of a removed platform as no longer available, and removes it when asked', async () => {
    serve(SERVED, [stored('ch-teams', 'teams')])
    api.delete.mockResolvedValue({ status: 'deleted' })
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    renderTab()

    const row = within(await screen.findByTestId('unavailable-channel-ch-teams'))
    expect(row.getByText('MS Teams')).toBeInTheDocument()
    expect(row.getByText(NO_LONGER_AVAILABLE_TEXT)).toBeInTheDocument()
    expect(screen.queryByTestId('channel-card-teams')).not.toBeInTheDocument()

    fireEvent.click(row.getByRole('button', { name: /Remove/ }))
    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/channels/ch-teams'))
  })

  it('removes nothing when the person does not confirm', async () => {
    serve(SERVED, [stored('ch-teams', 'teams')])
    vi.spyOn(window, 'confirm').mockReturnValue(false)
    renderTab()

    const row = within(await screen.findByTestId('unavailable-channel-ch-teams'))
    fireEvent.click(row.getByRole('button', { name: /Remove/ }))
    expect(api.delete).not.toHaveBeenCalled()
  })

  it('shows the failed state, never an empty list, when the platforms read fails, and retries', async () => {
    serve(new Error('Internal server error'), [])
    renderTab()

    expect(await screen.findByText(CHANNELS_LOAD_FAILED_TEXT)).toBeInTheDocument()
    expect(screen.queryAllByTestId(/^channel-card-/)).toHaveLength(0)

    serve(SERVED, [])
    fireEvent.click(screen.getByRole('button', { name: /Retry/ }))
    expect(await screen.findByTestId('channel-card-slack')).toBeInTheDocument()
  })

  it('shows the failed state when the platforms answer is not a list', async () => {
    serve({ platforms: SERVED }, [])
    renderTab()

    expect(await screen.findByText(CHANNELS_LOAD_FAILED_TEXT)).toBeInTheDocument()
  })

  it('shows the failed state when the stored channels read fails', async () => {
    serve(SERVED, new Error('Internal server error'))
    renderTab()

    expect(await screen.findByText(CHANNELS_LOAD_FAILED_TEXT)).toBeInTheDocument()
    expect(screen.queryAllByTestId(/^channel-card-/)).toHaveLength(0)
  })
})
