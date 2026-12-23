'use client'

/**
 * PRD-293 US-209, US-407 — the side column of the list: the most recent Test across the workspace's channels,
 * and, once a channel is stored, what uses them: the channel Auto's questions go to and the channels that
 * deliver notifications, with links to the sections that decide those.
 */
import { SideCard } from '@/components/settings/parts/section-frame'
import type { ChannelPlatform, ConnectedChannel } from '@/components/settings/channels/channel-types'
import { settingsSectionHref } from '@/lib/settings/sections'

import { latestTest, notifiedEvents, notifyingChannels, questionsChannel } from './channel-facts'
import { channelName } from './channel-platforms'
import {
  AUTO_QUESTIONS, NONE_YET, NOTIFICATIONS, NO_CHANNEL, NO_TEST_YET, OPEN_AUTO, OPEN_NOTIFICATIONS, USED_BY_TITLE,
  eventsWord,
} from './copy'
import { Fact, FactList, LastTestCard, SideLink } from './side-parts'

export interface ChannelsFactsProps {
  readonly platforms: readonly ChannelPlatform[]
  readonly channels: readonly ConnectedChannel[]
}

function UsedByCard({ platforms, channels }: ChannelsFactsProps) {
  const questions = questionsChannel(channels)
  const notifying = notifyingChannels(channels)
  const notified = notifying.map((channel) => `${channelName(platforms, channel)} · ${eventsWord(notifiedEvents(channel))}`)
  return (
    <SideCard title={USED_BY_TITLE} testId="channels-used-by">
      <FactList>
        <Fact label={AUTO_QUESTIONS} value={questions ? channelName(platforms, questions) : NO_CHANNEL} />
        <Fact label={NOTIFICATIONS} value={notified.length > 0 ? notified.join(', ') : NONE_YET} />
      </FactList>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        <SideLink href={settingsSectionHref('auto')}>{OPEN_AUTO}</SideLink>
        <SideLink href={settingsSectionHref('notifications')}>{OPEN_NOTIFICATIONS}</SideLink>
      </div>
    </SideCard>
  )
}

export function ChannelsFacts({ platforms, channels }: ChannelsFactsProps) {
  const latest = latestTest(channels)
  return (
    <>
      <LastTestCard
        test={latest?.test ?? null} none={NO_TEST_YET}
        platform={latest ? channelName(platforms, latest.channel) : undefined}
      />
      {channels.length > 0 && <UsedByCard platforms={platforms} channels={channels} />}
    </>
  )
}
