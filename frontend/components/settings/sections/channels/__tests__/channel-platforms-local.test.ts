/**
 * Channels in the local edition (2026-09-17): a platform the server says can poll starts on
 * polling (no public URL), a platform that cannot poll says inbound needs one. The modes come
 * from the server's list of platforms (PRD-293 US-112).
 */
import { describe, it, expect } from 'vitest'

import { defaultModeFor, needsPublicUrlLocally } from '@/components/settings/sections/channels/channel-platforms'
import type { ChannelMode, ChannelPlatform } from '@/components/settings/channels/channel-types'

function platform(id: string, modes: ChannelMode[]): ChannelPlatform {
  return { platform: id, display_name: id, modes, default_mode: modes[0], required_config: [], optional_config: [], connected: false }
}

const TELEGRAM = platform('telegram', ['webhook', 'polling'])
const SLACK = platform('slack', ['webhook'])
const WHATSAPP = platform('whatsapp', ['webhook'])

describe('channels in the local edition', () => {
  it('starts a polling-capable platform on polling locally and on the server default hosted', () => {
    expect(defaultModeFor(TELEGRAM, true)).toBe('polling')
    expect(defaultModeFor(TELEGRAM, false)).toBe('webhook')
  })

  it('starts a single-mode platform on its only mode', () => {
    expect(defaultModeFor(SLACK, true)).toBe('webhook')
    expect(defaultModeFor(WHATSAPP, false)).toBe('webhook')
  })

  it('flags platforms that cannot poll locally, never hosted, never one that can poll', () => {
    expect(needsPublicUrlLocally(SLACK, true)).toBe(true)
    expect(needsPublicUrlLocally(WHATSAPP, true)).toBe(true)
    expect(needsPublicUrlLocally(TELEGRAM, true)).toBe(false)
    expect(needsPublicUrlLocally(SLACK, false)).toBe(false)
  })
})
