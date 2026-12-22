'use client'

/**
 * PRD-293 US-407 — Settings → Channels (Connections), in the list shape (§4.5): the channels stored on this
 * workspace, the platforms the server can connect (US-112: the one list), and any stored channel on a platform no
 * longer served; one channel, or one platform to connect, opened in place (`?open=<id>`; the list again, with a
 * line, for an id this workspace lacks). The side column reads the channels' facts (US-209).
 *
 * Nothing here is saved with a section Save: connect, Test and Disconnect are each their own request, as today,
 * so the frame draws no Save bar and never asks before leaving. An editor or a viewer (D29) reads every value as
 * text, with no control.
 */
import { useSearchParams } from 'next/navigation'

import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { ChannelPlatform, ConnectedChannel } from '@/components/settings/channels/channel-types'

import { groupsOf, openedOf } from './channel-groups'
import { ChannelList } from './channel-list'
import { ChannelOpen } from './channel-open'
import { ChannelOpenSide } from './channel-open-side'
import { channelName } from './channel-platforms'
import { ChannelsFacts } from './channels-facts'
import { ConnectOpen, ConnectOpenSide } from './connect-open'
import { FAILED_DETAIL, NOT_FOUND, OPEN_PARAM } from './copy'
import { CANCELLED_NOTE, SLACK_CANCELLED, SLACK_PARAM } from './slack-connect'
import { useChannelPlatforms, useConnectedChannels } from './use-channels'

const LOADING_CARDS: LoadingCards = { main: 2, side: 1 }

interface ColumnsProps {
  readonly platforms: readonly ChannelPlatform[]
  readonly channels: readonly ConnectedChannel[]
  readonly openId: string | null
  readonly readOnly: boolean
  /** PRD-314: the person pressed Cancel in Slack. */
  readonly slackCancelled: boolean
}

/** The two columns: an opened channel, a platform's connect form, or the list. */
function columnsOf({ platforms, channels, openId, readOnly, slackCancelled }: ColumnsProps) {
  const opened = openedOf(openId, platforms, channels)
  if (opened?.kind === 'channel') {
    const name = channelName(platforms, opened.channel)
    return {
      main: <ChannelOpen channel={opened.channel} platform={opened.platform} name={name} readOnly={readOnly} />,
      side: <ChannelOpenSide channel={opened.channel} />,
    }
  }
  if (opened?.kind === 'connect') {
    return {
      main: <ConnectOpen key={opened.platform.platform} platform={opened.platform} readOnly={readOnly} />,
      side: <ConnectOpenSide platform={opened.platform} />,
    }
  }
  return {
    main: (
      <>
        {opened?.kind === 'missing' && (
          <p role="status" className="m-0 text-[13px] text-muted-foreground" data-testid="channel-not-found">{NOT_FOUND}</p>
        )}
        {slackCancelled && (
          <p role="status" className="m-0 text-[13px] text-muted-foreground" data-testid="slack-cancelled">{CANCELLED_NOTE}</p>
        )}
        <ChannelList groups={groupsOf(platforms, channels)} servedCount={platforms.length} readOnly={readOnly} />
      </>
    ),
    side: <ChannelsFacts platforms={platforms} channels={channels} />,
  }
}

export function ChannelsSection({ readOnly }: SectionBodyProps) {
  const platforms = useChannelPlatforms()
  const channels = useConnectedChannels()
  const params = useSearchParams()
  const openId = params?.get(OPEN_PARAM) ?? null
  const slackCancelled = params?.get(SLACK_PARAM) === SLACK_CANCELLED
  const columns = platforms.data && channels.data
    ? columnsOf({ platforms: platforms.data, channels: channels.data, openId, readOnly, slackCancelled })
    : null
  return (
    <SectionFrame
      section="channels" readOnly={readOnly} read={sectionReadOf([platforms, channels], FAILED_DETAIL)}
      loadingCards={LOADING_CARDS} main={columns?.main ?? null} side={columns?.side ?? null}
    />
  )
}
