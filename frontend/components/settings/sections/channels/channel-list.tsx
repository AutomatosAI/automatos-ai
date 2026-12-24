'use client'

/**
 * PRD-293 US-112, US-407 — the list shape of Settings → Channels: Connected (each stored channel on a served
 * platform, its account and state, Start when it is stopped, Test and Disconnect), Available (each served platform
 * with no channel, and Connect, which opens its form in place) and, when there is one, No longer available (a stored
 * channel on a platform the server no longer serves, said in words, and Remove). A failed read never reaches here:
 * the section frame shows the failed card.
 */
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { ChannelPlatform, ConnectedChannel } from '@/components/settings/channels/channel-types'

import { AddToSlack } from './add-to-slack'
import { ChannelActionButtons } from './channel-actions'
import type { ChannelGroups } from './channel-groups'
import { ChannelListRow, openChannelHref } from './channel-list-row'
import { isStopped, offersReconnect, removedInSlack, storedPlatformName } from './channel-platforms'
import { ChannelStateWord } from './channel-state-word'
import {
  ALL_CONNECTED, AVAILABLE_ANCHOR, AVAILABLE_LINE, AVAILABLE_TITLE, CONNECT, CONNECTED_LINE, CONNECTED_TITLE,
  NOTHING_CONNECTED, NOTHING_CONNECTED_HINT, NO_LONGER_AVAILABLE_TEXT, NO_PLATFORMS, UNAVAILABLE_LINE,
  UNAVAILABLE_TITLE, connectedAs,
} from './copy'
import { REMOVED_IN_SLACK } from './slack-connect'

const LIST_CLASS = 'm-0 flex list-none flex-col divide-y divide-border/60 p-0'
const NOTE_CLASS = 'm-0 py-4 text-[13px] leading-normal text-muted-foreground'

export interface ChannelListProps {
  readonly groups: ChannelGroups
  readonly servedCount: number
  readonly readOnly: boolean
}

function lineOf(channel: ConnectedChannel): string | null {
  if (removedInSlack(channel)) return REMOVED_IN_SLACK
  if (channel.connected_as) return connectedAs(channel.connected_as)
  return channel.state === 'error' ? channel.last_error : null
}

function ConnectedCard({ groups, readOnly }: Pick<ChannelListProps, 'groups' | 'readOnly'>) {
  return (
    <SettingsCard alwaysOpen title={CONNECTED_TITLE} description={CONNECTED_LINE} testId="channels-connected">
      {groups.connected.length === 0 ? (
        <div className="flex flex-col gap-1 py-4" data-testid="channels-empty">
          <p className="m-0 text-sm font-medium text-foreground">{NOTHING_CONNECTED}</p>
          <p className="m-0 text-[13px] leading-normal text-muted-foreground">{NOTHING_CONNECTED_HINT}</p>
        </div>
      ) : (
        <ul className={LIST_CLASS} aria-label={CONNECTED_TITLE}>
          {groups.connected.map(({ channel, platform }) => {
            const name = platform?.display_name ?? channel.platform
            return (
              <ChannelListRow
                key={channel.id} openId={channel.id} platformId={channel.platform} name={name} line={lineOf(channel)}
                testId={`channel-${channel.id}`} state={<ChannelStateWord state={channel.state} />}
                actions={readOnly ? undefined : (
                  <ChannelActionButtons
                    channelId={channel.id} name={name} served addToSlack={offersReconnect(platform, channel)}
                    startable={isStopped(channel)} testable={!removedInSlack(channel)}
                  />
                )}
              />
            )
          })}
        </ul>
      )}
    </SettingsCard>
  )
}

function AvailableRow({ platform, readOnly }: { readonly platform: ChannelPlatform; readonly readOnly: boolean }) {
  const connect = (
    <div className="flex flex-wrap gap-2">
      {platform.one_click && <AddToSlack />}
      <Button asChild variant="outline" className={OUTLINE_BUTTON}>
        <Link href={openChannelHref(platform.platform)}>{CONNECT}</Link>
      </Button>
    </div>
  )
  return (
    <ChannelListRow
      openId={platform.platform} platformId={platform.platform} name={platform.display_name}
      testId={`platform-${platform.platform}`}
      state={<ChannelStateWord state="not_connected" />} actions={readOnly ? undefined : connect}
    />
  )
}

function AvailableCard({ groups, servedCount, readOnly }: ChannelListProps) {
  return (
    <div id={AVAILABLE_ANCHOR} className="scroll-mt-6">
      <SettingsCard alwaysOpen title={AVAILABLE_TITLE} description={AVAILABLE_LINE} testId="channels-available">
        {groups.available.length === 0 ? (
          <p className={NOTE_CLASS}>{servedCount === 0 ? NO_PLATFORMS : ALL_CONNECTED}</p>
        ) : (
          <ul className={LIST_CLASS} aria-label={AVAILABLE_TITLE}>
            {groups.available.map((platform) => <AvailableRow key={platform.platform} platform={platform} readOnly={readOnly} />)}
          </ul>
        )}
      </SettingsCard>
    </div>
  )
}

function UnavailableCard({ channels, readOnly }: { readonly channels: readonly ConnectedChannel[]; readonly readOnly: boolean }) {
  return (
    <SettingsCard alwaysOpen title={UNAVAILABLE_TITLE} description={UNAVAILABLE_LINE} testId="channels-unavailable">
      <ul className={LIST_CLASS} aria-label={UNAVAILABLE_TITLE}>
        {channels.map((channel) => {
          const name = storedPlatformName(channel.platform)
          return (
            <ChannelListRow
              key={channel.id} openId={channel.id} platformId={channel.platform} name={name} line={NO_LONGER_AVAILABLE_TEXT}
              testId={`unavailable-channel-${channel.id}`} state={<ChannelStateWord state={channel.state} />}
              actions={readOnly ? undefined : <ChannelActionButtons channelId={channel.id} name={name} served={false} />}
            />
          )
        })}
      </ul>
    </SettingsCard>
  )
}

export function ChannelList({ groups, servedCount, readOnly }: ChannelListProps) {
  return (
    <>
      <ConnectedCard groups={groups} readOnly={readOnly} />
      <AvailableCard groups={groups} servedCount={servedCount} readOnly={readOnly} />
      {groups.unavailable.length > 0 && <UnavailableCard channels={groups.unavailable} readOnly={readOnly} />}
    </>
  )
}
