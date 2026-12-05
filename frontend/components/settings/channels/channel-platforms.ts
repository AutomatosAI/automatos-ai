/**
 * PRD-293 US-112: what the Channels screen derives from the server's list of platforms.
 *
 * The server says which platforms exist, their names, fields and connection modes. The screen
 * keeps only what the server does not say: a short mark and a setup-guide link per platform,
 * with a neutral fallback for a platform the screen does not know yet.
 */
import { isLocal } from '@/lib/auth-edition'
import { PLATFORM_LABEL } from '@/lib/channels/types'
import type { ChannelConfigField, ChannelMode, ChannelPlatform, ConnectedChannel } from './channel-types'

interface PlatformExtras {
  mark: string
  helpLink?: string
}

const PLATFORM_EXTRAS: Readonly<Record<string, PlatformExtras>> = {
  whatsapp: { mark: 'WA', helpLink: 'https://developers.facebook.com/docs/whatsapp/cloud-api/get-started' },
  telegram: { mark: 'TG', helpLink: 'https://core.telegram.org/bots#botfather' },
  slack: { mark: 'SL', helpLink: 'https://api.slack.com/apps' },
  discord: { mark: 'DC', helpLink: 'https://discord.com/developers/applications' },
  webhook: { mark: 'WH' },
}

const MARK_LENGTH = 2

const MODE_COPY: Readonly<Record<ChannelMode, { label: string; hint: string }>> = {
  webhook: {
    label: 'Webhook',
    hint: 'The platform sends each incoming message to this orchestrator. No long-running process.',
  },
  polling: {
    label: 'Polling',
    hint: "This orchestrator fetches incoming messages itself, so no public URL is needed. It replaces the platform's webhook.",
  },
}

export const NO_LONGER_AVAILABLE_TEXT =
  'No longer available: this platform can no longer be connected. The channel is kept until you remove it.'

/** The short mark drawn on a platform's card. */
export function platformMark(platform: ChannelPlatform): string {
  return PLATFORM_EXTRAS[platform.platform]?.mark ?? platform.display_name.slice(0, MARK_LENGTH).toUpperCase()
}

/** The platform's setup guide, when the screen knows one. */
export function platformHelpLink(platformId: string): string | undefined {
  return PLATFORM_EXTRAS[platformId]?.helpLink
}

/** A stored channel's platform name, for a platform the server no longer serves. */
export function storedPlatformName(platformId: string): string {
  return PLATFORM_LABEL[platformId] ?? platformId
}

/** Whether the platform offers a choice of connection mode. */
export function hasModeChoice(platform: ChannelPlatform): boolean {
  return platform.modes.length > 1
}

/** A mode's label; the server's default mode is marked as recommended. */
export function modeLabel(platform: ChannelPlatform, mode: ChannelMode): string {
  const label = MODE_COPY[mode]?.label ?? mode
  return mode === platform.default_mode ? `${label} (recommended)` : label
}

export function modeHint(mode: ChannelMode): string {
  return MODE_COPY[mode]?.hint ?? ''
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
export function missingRequired(platform: ChannelPlatform, config: Record<string, string>): ChannelConfigField[] {
  return platform.required_config.filter((field) => !(config[field.key] ?? '').trim())
}

/** The workspace's channel on this platform, if it has one. */
export function connectedOn(channels: readonly ConnectedChannel[], platformId: string): ConnectedChannel | undefined {
  return channels.find((channel) => channel.platform === platformId)
}

/** The stored channels whose platform the server no longer serves. */
export function noLongerAvailable(
  channels: readonly ConnectedChannel[],
  platforms: readonly ChannelPlatform[],
): ConnectedChannel[] {
  const served = new Set(platforms.map((platform) => platform.platform))
  return channels.filter((channel) => !served.has(channel.platform))
}
