'use client'

/**
 * PRD-293 US-407 — Channels' one head action, "Connect a channel": it shows the Available card (the list, at
 * its anchor), where each platform has Connect. Drawn for a manager only, and only once the reads say a platform
 * can still be connected; it reads the section's own queries, so it asks the server nothing more.
 */
import Link from 'next/link'
import { Plus } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { PART_BUTTON } from '@/components/settings/parts/chips'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { settingsSectionHref } from '@/lib/settings/sections'

import { groupsOf } from './channel-groups'
import { AVAILABLE_ANCHOR, CONNECT_A_CHANNEL } from './copy'
import { useChannelPlatforms, useConnectedChannels } from './use-channels'

const AVAILABLE_HREF = settingsSectionHref('channels', { hash: AVAILABLE_ANCHOR })

export function ChannelsHeadAction({ readOnly }: SectionBodyProps) {
  const platforms = useChannelPlatforms()
  const channels = useConnectedChannels()
  if (readOnly || !platforms.data || !channels.data) return null
  if (groupsOf(platforms.data, channels.data).available.length === 0) return null
  return (
    <Button asChild className={PART_BUTTON}>
      <Link href={AVAILABLE_HREF} data-testid="channels-connect-action">
        <Plus className="h-[15px] w-[15px]" aria-hidden="true" />
        {CONNECT_A_CHANNEL}
      </Link>
    </Button>
  )
}
