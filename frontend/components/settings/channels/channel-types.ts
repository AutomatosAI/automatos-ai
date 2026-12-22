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
  /** PRD-293 US-209: the workspace has a connected channel on this platform. */
  connected: boolean
  /** PRD-314: this install has the shared Slack app, so "Add to Slack" is offered beside the form. */
  one_click?: boolean
}

/** PRD-293 US-209: a channel's state in words (connected, not connected, error). */
export type ChannelState = 'connected' | 'not_connected' | 'error'

/** The outcome and time of a channel's last Test. */
export interface ChannelLastTest {
  ok: boolean
  at: string
}

/** What uses a channel: Auto's questions, the notification events it delivers, its default agent. */
export type ChannelUse =
  | { use: 'auto_questions' }
  | { use: 'notifications'; events: string[] }
  | { use: 'agent'; agent_id: number; name: string }

export interface ConnectedChannel {
  id: string
  platform: string
  status: 'active' | 'inactive' | 'error' | string
  state: ChannelState
  /** The account it is connected as ("Connected as ..."); null where the platform names none. */
  connected_as: string | null
  mode: ChannelMode | string
  /** Shown to the workspace's managers only; null for every other role. */
  webhook_url: string | null
  last_verified: string | null
  /** The last error's text, with nothing secret in it. */
  last_error: string | null
  last_test: ChannelLastTest | null
  used_by: ChannelUse[]
  message_count: number
  /** When its last message came in; null when none is recorded. */
  last_activity_at: string | null
  /** When it was connected. */
  created_at: string | null
  /** When a person last set its credentials, and that person's name; both null when no person did. */
  set_at: string | null
  set_by_name: string | null
  /** What lets an incoming message through (`orchestrator/channels/facts.py` `channel_view`); null when unset. */
  trigger_mode?: string | null
  /** PRD-314: connected with "Add to Slack", so it has no pasted credentials. */
  shared_app?: boolean
  /** PRD-314: only "Add to Slack" brings it back: the app was removed in Slack, or its token stopped working. */
  reconnect?: boolean
}

/** What disconnecting answers; `notice` is what is left for the person to do on the platform. */
export interface RemovedChannel {
  status?: string
  notice?: string | null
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
