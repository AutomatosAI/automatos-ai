/**
 * PRD-293 US-209, US-407 — the facts the side column reads from the channels read: the latest Test across the
 * workspace's channels, what uses each channel, what happens to a message that comes in, and a moment in words.
 * Each is read from the answer as it is; nothing here asks the server.
 */
import type { ChannelLastTest, ConnectedChannel } from '@/components/settings/channels/channel-types'

import { TRIGGER_WORDS } from './copy'

/** A stored channel as `GET /api/channels` answers it: its trigger mode rides the answer beside the typed facts. */
export type ChannelRow = ConnectedChannel & { readonly trigger_mode?: string | null }

const DATE_LOCALE = 'en-GB'
const DATE_FORMAT: Intl.DateTimeFormatOptions = {
  day: 'numeric', month: 'long', year: 'numeric', hour: '2-digit', minute: '2-digit',
}

/** "5 December 2026 at 09:12", or null when the moment is missing or cannot be read. */
export function momentWords(at: string | null | undefined): string | null {
  if (!at) return null
  const moment = new Date(at)
  if (Number.isNaN(moment.getTime())) return null
  return new Intl.DateTimeFormat(DATE_LOCALE, DATE_FORMAT).format(moment)
}

export interface LatestTest {
  readonly channel: ConnectedChannel
  readonly test: ChannelLastTest
}

function testedAt(test: ChannelLastTest): number {
  const at = new Date(test.at).getTime()
  return Number.isNaN(at) ? 0 : at
}

/** The most recent Test across the channels; null when none has been tested. */
export function latestTest(channels: readonly ConnectedChannel[]): LatestTest | null {
  return channels.reduce<LatestTest | null>((latest, channel) => {
    const test = channel.last_test
    if (!test) return latest
    return latest && testedAt(latest.test) >= testedAt(test) ? latest : { channel, test }
  }, null)
}

/** The channel Auto's questions go to, if one does. */
export function questionsChannel(channels: readonly ConnectedChannel[]): ConnectedChannel | undefined {
  return channels.find((channel) => (channel.used_by ?? []).some((use) => use.use === 'auto_questions'))
}

/** How many notification events the channel delivers. */
export function notifiedEvents(channel: ConnectedChannel): number {
  return (channel.used_by ?? []).reduce((count, use) => (use.use === 'notifications' ? count + use.events.length : count), 0)
}

/** The channels that deliver at least one notification event. */
export function notifyingChannels(channels: readonly ConnectedChannel[]): ConnectedChannel[] {
  return channels.filter((channel) => notifiedEvents(channel) > 0)
}

/** The channel's default agent's name, when it has one of this workspace's agents. */
export function defaultAgentName(channel: ConnectedChannel): string | null {
  const agent = (channel.used_by ?? []).find((use) => use.use === 'agent')
  return agent && agent.use === 'agent' ? agent.name : null
}

/** What happens to a message that comes in on the channel, in words; null when the read does not say. */
export function incomingWords(channel: ChannelRow): string | null {
  const mode = channel.trigger_mode
  return mode ? TRIGGER_WORDS[mode] ?? null : null
}
