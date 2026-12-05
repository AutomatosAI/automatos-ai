'use client'

/**
 * PRD-293 US-407 — a stored channel opened in place (`/settings/channels?open=<id>`), the main column: its head
 * (back to the list, its name, its state, and for a manager Test and Disconnect, or Remove for a platform no
 * longer served) and its Connection card. Nothing here is saved with a section Save, so the frame draws no Save
 * bar and leaving never asks. Once the channel is disconnected the list is shown again.
 */
import { useRouter } from 'next/navigation'

import type { ChannelPlatform } from '@/components/settings/channels/channel-types'
import { settingsSectionHref } from '@/lib/settings/sections'

import { ChannelActionButtons } from './channel-actions'
import type { ChannelRow } from './channel-facts'
import { ChannelStateWord } from './channel-state-word'
import { ConnectionCard } from './connection-card'
import { NO_LONGER_AVAILABLE_TEXT, OPEN_LINE } from './copy'
import { OpenHead } from './open-head'

export interface ChannelOpenProps {
  readonly channel: ChannelRow
  readonly platform: ChannelPlatform | undefined
  readonly name: string
  readonly readOnly: boolean
}

export function ChannelOpen({ channel, platform, name, readOnly }: ChannelOpenProps) {
  const router = useRouter()
  const served = platform !== undefined
  const actions = readOnly ? undefined : (
    <ChannelActionButtons
      channelId={channel.id} name={name} served={served}
      onRemoved={() => router.replace(settingsSectionHref('channels'))}
    />
  )
  return (
    <div className="flex flex-col gap-4" data-testid={`channel-open-${channel.id}`}>
      <OpenHead
        name={name} line={served ? OPEN_LINE : NO_LONGER_AVAILABLE_TEXT}
        state={<ChannelStateWord state={channel.state} />} actions={actions}
      />
      <ConnectionCard channel={channel} platform={platform} name={name} readOnly={readOnly} />
    </div>
  )
}
