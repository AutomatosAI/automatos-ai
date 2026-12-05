/**
 * PRD-293 US-409 — the preview is a GET and Replace a POST with no body, at their paths, through apiClient;
 * each answer is handed back as it came and a refusal is passed on.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const get = vi.hoisted(() => vi.fn())
const post = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { get, post } }))

import {
  previewWebhookAddressReplace,
  replaceWebhookAddress,
  type WebhookAddressPreview,
  type WebhookAddressReplaced,
} from '../webhook-address'

const PREVIEW: WebhookAddressPreview = {
  channels: [
    { id: 'c1', platform: 'telegram', name: 'Telegram', re_registers: true, step: null },
    { id: 'c2', platform: 'slack', name: 'Slack', re_registers: false, step: 'Copy its new address from Channels.' },
  ],
  elsewhere: [],
  outside: 'Anything else you gave the address to stops reaching this workspace.',
}

const REPLACED: WebhookAddressReplaced = {
  channels: [{ id: 'c1', platform: 'telegram', name: 'Telegram', outcome: 're_registered', note: 'Done.' }],
  webhook_url: 'https://api.example.test/api/webhooks/ws/new',
  webhook_key: 'new',
}

afterEach(() => {
  get.mockReset()
  post.mockReset()
})

describe('previewWebhookAddressReplace', () => {
  it('gets the preview path and answers the preview', async () => {
    get.mockResolvedValue(PREVIEW)

    await expect(previewWebhookAddressReplace()).resolves.toEqual(PREVIEW)

    expect(get).toHaveBeenCalledWith('/api/workspaces/current/webhook-address/replace-preview')
    expect(post).not.toHaveBeenCalled()
  })
})

describe('replaceWebhookAddress', () => {
  it('posts to the replace path with no body and answers the outcome', async () => {
    post.mockResolvedValue(REPLACED)

    await expect(replaceWebhookAddress()).resolves.toEqual(REPLACED)

    expect(post).toHaveBeenCalledWith('/api/workspaces/current/webhook-address/replace')
    expect(get).not.toHaveBeenCalled()
  })

  it('passes a refusal on', async () => {
    post.mockRejectedValue(new Error('The address can be replaced 5 times an hour in a workspace.'))

    await expect(replaceWebhookAddress()).rejects.toThrow('times an hour')
  })
})
