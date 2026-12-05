/**
 * PRD-293 US-112: the shapes behind Settings → Channels.
 *
 * - `ChannelPlatform`: one entry of `GET /api/channels/platforms`, the server's one list of the
 *   platforms a channel can be connected to (one per channel driver, with the fields it needs).
 * - `ConnectedChannel`: one row of `GET /api/channels`, the workspace's stored channels. A row's
 *   platform may no longer be served (its driver is gone); the row is still listed.
 */

export const CHANNEL_PLATFORMS_PATH = '/api/channels/platforms'
export const CHANNELS_PATH = '/api/channels'

export type ChannelMode = 'webhook' | 'polling'

export interface ChannelConfigField {
  key: string
  label: string
  placeholder: string
}

export interface ChannelPlatform {
  platform: string
  display_name: string
  modes: ChannelMode[]
  default_mode: ChannelMode
  required_config: ChannelConfigField[]
  optional_config: ChannelConfigField[]
}

export interface ConnectedChannel {
  id: string
  platform: string
  status: 'active' | 'inactive' | 'error' | string
  mode: ChannelMode | string
  /** Shown to the workspace's managers only; null for every other role. */
  webhook_url: string | null
  last_verified: string | null
  last_error: string | null
  message_count: number
  last_activity_at: string | null
  created_at: string | null
}

/** A driver's verify outcome, as connect (`test`) and Test answer it. */
export interface ChannelVerify {
  status?: 'connected' | 'error' | string
  detail?: string
  bot_name?: string | null
  team?: { name?: string } | null
}

export interface ConnectChannelRequest {
  platform: string
  config: Record<string, string>
  mode: ChannelMode
}

export interface ConnectChannelAnswer {
  id: string
  status: string
  test?: ChannelVerify
}
