/**
 * PRD-293 US-112, US-407: what Settings → Channels derives from the server's list of platforms and the
 * workspace's stored channels.
 *
 * The server says which platforms exist, their names, fields and connection modes. The screen keeps only what
 * the server does not say: a setup-guide link per platform it knows.
 */
import { isLocal } from '@/lib/auth-edition'
import { PLATFORM_LABEL } from '@/lib/channels/types'
import type {
  ChannelConfigField, ChannelMode, ChannelPlatform, ConnectedChannel,
} from '@/components/settings/channels/channel-types'

import { MODE_COPY, RECOMMENDED } from './copy'

const HELP_LINKS: Readonly<Record<string, string>> = {
  whatsapp: 'https://developers.facebook.com/docs/whatsapp/cloud-api/get-started',
  telegram: 'https://core.telegram.org/bots#botfather',
  slack: 'https://api.slack.com/apps',
  discord: 'https://discord.com/developers/applications',
}

const OUTBOUND_ONLY_PLATFORMS: ReadonlySet<string> = new Set(['discord'])

/** True when a channel platform currently supports outbound notifications only (PRD-304 Wave 2). */
export function isOutboundOnlyPlatform(platformId: string): boolean {
  return OUTBOUND_ONLY_PLATFORMS.has(platformId.trim().toLowerCase())
}

/** The initial drawn beside a platform's name. */
export function markOf(name: string): string {
  return name.charAt(0).toUpperCase()
}

/** The platform's setup guide, when the screen knows one. */
export function platformHelpLink(platformId: string): string | undefined {
  return HELP_LINKS[platformId]
}

/** PRD-314: whether "Add to Slack" is offered on a stored channel, to connect it again. */
export function offersReconnect(platform: ChannelPlatform | undefined, channel: ConnectedChannel): boolean {
  return Boolean(platform?.one_click && channel.reconnect)
}

/** PRD-314: whether the app was removed in Slack, so there is no connection left to test. */
export function removedInSlack(channel: ConnectedChannel): boolean {
  return Boolean(channel.reconnect && channel.state === 'not_connected')
}

/** Stopped, with its connection still stored, so Start turns it on again. */
export function isStopped(channel: ConnectedChannel): boolean {
  return channel.state === 'not_connected' && !removedInSlack(channel)
}

/** A stored channel's platform name, for a platform the server no longer serves. */
export function storedPlatformName(platformId: string): string {
  return PLATFORM_LABEL[platformId] ?? platformId
}

/** Whether the platform offers a choice of connection mode. */
export function hasModeChoice(platform: ChannelPlatform): boolean {
  return platform.modes.length > 1
}

/** A mode's name, as a stored channel's mode is shown. */
export function modeName(mode: string): string {
  return MODE_COPY[mode as ChannelMode]?.label ?? mode
}

/** A mode's label in the connect form; the server's default mode is marked as recommended. */
export function modeLabel(platform: ChannelPlatform, mode: ChannelMode): string {
  const label = modeName(mode)
  return mode === platform.default_mode ? `${label} ${RECOMMENDED}` : label
}

export function modeHint(mode: string): string {
  return MODE_COPY[mode as ChannelMode]?.hint ?? ''
}

/**
 * The mode a new connection starts in. A local install cannot receive webhooks without a tunnel,
 * so a platform that can poll starts on polling there; otherwise the server's default mode.
 */
export function defaultModeFor(platform: ChannelPlatform, local: boolean = isLocal): ChannelMode {
  if (local && platform.modes.includes('polling')) return 'polling'
  return platform.default_mode
}

/** In the local edition a platform that cannot poll needs a public URL for inbound messages. */
export function needsPublicUrlLocally(platform: ChannelPlatform, local: boolean = isLocal): boolean {
  return local && !platform.modes.includes('polling')
}

/** The required fields left empty in `config`. */
export function missingRequired(platform: ChannelPlatform, config: Readonly<Record<string, string>>): ChannelConfigField[] {
  return platform.required_config.filter((field) => !(config[field.key] ?? '').trim())
}

/** The workspace's channel on this platform, if it has one. */
export function connectedOn(channels: readonly ConnectedChannel[], platformId: string): ConnectedChannel | undefined {
  return channels.find((channel) => channel.platform === platformId)
}

/** The served platform a stored channel is on, or undefined when the server no longer serves it. */
export function platformOf(platforms: readonly ChannelPlatform[], channel: ConnectedChannel): ChannelPlatform | undefined {
  return platforms.find((platform) => platform.platform === channel.platform)
}

/** A stored channel's name: its served platform's name, else the name the screen knows for it. */
export function channelName(platforms: readonly ChannelPlatform[], channel: ConnectedChannel): string {
  return platformOf(platforms, channel)?.display_name ?? storedPlatformName(channel.platform)
}
