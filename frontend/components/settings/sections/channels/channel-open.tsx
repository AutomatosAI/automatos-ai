'use client'

/**
 * PRD-293 US-407 — a stored channel opened in place (`/settings/channels?open=<id>`), the main column: its head
 * (back to the list, its name, its state, and for a manager Start when it is stopped, Test and Disconnect, or Remove
 * for a platform no longer served) and its Connection card. Nothing here is saved with a section Save, so the frame
 * draws no Save bar and leaving never asks. Once the channel is disconnected the list is shown again.
 */
import { useRouter } from 'next/navigation'

import type { ChannelPlatform, ConnectedChannel } from '@/components/settings/channels/channel-types'
import { settingsSectionHref } from '@/lib/settings/sections'

import { ChannelActionButtons } from './channel-actions'
import { isStopped, offersReconnect, removedInSlack } from './channel-platforms'
import { ChannelStateWord } from './channel-state-word'
import { ConnectionCard } from './connection-card'
import { NO_LONGER_AVAILABLE_TEXT, OPEN_LINE } from './copy'
import { OpenHead } from './open-head'
import { REMOVED_IN_SLACK } from './slack-connect'

export interface ChannelOpenProps {
  readonly channel: ConnectedChannel
  readonly platform: ChannelPlatform | undefined
  readonly name: string
  readonly readOnly: boolean
}

function lineOf(channel: ConnectedChannel, served: boolean): string {
  if (!served) return NO_LONGER_AVAILABLE_TEXT
  return removedInSlack(channel) ? REMOVED_IN_SLACK : OPEN_LINE
}

export function ChannelOpen({ channel, platform, name, readOnly }: ChannelOpenProps) {
  const router = useRouter()
  const served = platform !== undefined
  const actions = readOnly ? undefined : (
    <ChannelActionButtons
      channelId={channel.id} name={name} served={served} addToSlack={offersReconnect(platform, channel)}
      startable={served && isStopped(channel)} testable={!removedInSlack(channel)}
      onRemoved={() => router.replace(settingsSectionHref('channels'))}
    />
  )
  return (
    <div className="flex flex-col gap-4" data-testid={`channel-open-${channel.id}`}>
      <OpenHead
        name={name} line={lineOf(channel, served)}
        state={<ChannelStateWord state={channel.state} />} actions={actions}
      />
      <ConnectionCard channel={channel} platform={platform} name={name} readOnly={readOnly} />
    </div>
  )
}
