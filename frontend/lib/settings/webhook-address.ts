/**
 * PRD-293 US-409 (D22) — Settings → Webhooks → Replace address, through apiClient.
 *
 * `GET /api/workspaces/current/webhook-address/replace-preview` says what Replace will do and changes nothing:
 * each connected channel whose platform posts to the workspace's address, whether Automatos gives that platform
 * the new address itself (`re_registers`) and, when not, the one step the person takes (`step`); each other
 * holder the workspace's settings name (`elsewhere`); and a sentence on what Automatos cannot know of (`outside`).
 *
 * `POST /api/workspaces/current/webhook-address/replace` issues a new address; the old one stops working at once.
 * The answer lists each channel's outcome with one sentence, and carries the new address once (`webhook_url` and
 * `webhook_key`, as the workspace read gives them). Owners and admins; limited per workspace (429 past it).
 */
import { apiClient } from '@/lib/api-client'

const WEBHOOK_ADDRESS_PATH = '/api/workspaces/current/webhook-address'
const WEBHOOK_ADDRESS_PREVIEW_PATH = `${WEBHOOK_ADDRESS_PATH}/replace-preview`
const WEBHOOK_ADDRESS_REPLACE_PATH = `${WEBHOOK_ADDRESS_PATH}/replace`

/** A channel in the preview. `step` is null when `re_registers` is true. */
export interface WebhookAddressPreviewChannel {
  readonly id: string
  readonly platform: string
  readonly name: string
  readonly re_registers: boolean
  readonly step: string | null
}

export interface WebhookAddressPreview {
  readonly channels: readonly WebhookAddressPreviewChannel[]
  readonly elsewhere: readonly string[]
  readonly outside: string
}

export type WebhookAddressOutcome = 're_registered' | 'must_reconnect' | 'failed'

export interface WebhookAddressChannelOutcome {
  readonly id: string
  readonly platform: string
  readonly name: string
  readonly outcome: WebhookAddressOutcome
  readonly note: string
}

export interface WebhookAddressReplaced {
  readonly channels: readonly WebhookAddressChannelOutcome[]
  readonly webhook_url: string | null
  readonly webhook_key: string | null
}

/** What Replace will do; nothing is changed. */
export function previewWebhookAddressReplace(): Promise<WebhookAddressPreview> {
  return apiClient.get<WebhookAddressPreview>(WEBHOOK_ADDRESS_PREVIEW_PATH)
}

/** Replace the workspace's webhook address; answers each channel's outcome and the new address. */
export function replaceWebhookAddress(): Promise<WebhookAddressReplaced> {
  return apiClient.post<WebhookAddressReplaced>(WEBHOOK_ADDRESS_REPLACE_PATH)
}
