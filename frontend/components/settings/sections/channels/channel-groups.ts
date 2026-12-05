/**
 * PRD-293 US-112, US-407 — the list shape of Settings → Channels, from the two reads:
 * - connected: every stored channel whose platform the server serves (its state says whether it works now);
 * - available: every served platform with no stored channel, which can be connected;
 * - no longer available: every stored channel whose platform the server no longer serves, kept until removed.
 *
 * And what `?open=` names: a stored channel by its id, or a served platform by its id (its channel when it has
 * one, else its connect form); anything else is not on this workspace.
 */
import type { ChannelPlatform, ConnectedChannel } from '@/components/settings/channels/channel-types'

import { connectedOn, platformOf } from './channel-platforms'

export interface ChannelOnPlatform {
  readonly channel: ConnectedChannel
  /** The served platform; undefined for a channel on a platform no longer served. */
  readonly platform: ChannelPlatform | undefined
}

export interface ChannelGroups {
  readonly connected: readonly ChannelOnPlatform[]
  readonly available: readonly ChannelPlatform[]
  readonly unavailable: readonly ConnectedChannel[]
}

export function groupsOf(platforms: readonly ChannelPlatform[], channels: readonly ConnectedChannel[]): ChannelGroups {
  const connected = channels.flatMap((channel) => {
    const platform = platformOf(platforms, channel)
    return platform ? [{ channel, platform }] : []
  })
  return {
    connected,
    available: platforms.filter((platform) => !connectedOn(channels, platform.platform)),
    unavailable: channels.filter((channel) => !platformOf(platforms, channel)),
  }
}

export type Opened =
  | { readonly kind: 'channel'; readonly channel: ConnectedChannel; readonly platform: ChannelPlatform | undefined }
  | { readonly kind: 'connect'; readonly platform: ChannelPlatform }
  | { readonly kind: 'missing' }

/** What `?open=<id>` opens; null when nothing is asked for. */
export function openedOf(
  openId: string | null,
  platforms: readonly ChannelPlatform[],
  channels: readonly ConnectedChannel[],
): Opened | null {
  if (openId === null) return null
  const byId = channels.find((channel) => channel.id === openId)
  if (byId) return { kind: 'channel', channel: byId, platform: platformOf(platforms, byId) }
  const platform = platforms.find((served) => served.platform === openId)
  if (!platform) return { kind: 'missing' }
  const stored = connectedOn(channels, platform.platform)
  return stored ? { kind: 'channel', channel: stored, platform } : { kind: 'connect', platform }
}
