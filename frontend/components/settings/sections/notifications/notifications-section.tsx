'use client'

/**
 * PRD-293 US-113, US-403 — Settings → Notifications (You, everyone's): where each of the dispatcher's events goes,
 * in the server's groups (D16), saved with the section's one Save; and "Pause suggestions", the person's own switch,
 * saved at once. The side column says which destinations deliver in this workspace, with the way to Channels.
 *
 * - An event that is a person's own is set by that person. An event for the whole workspace is set by an owner or
 *   admin and saved as the workspace's row (D36); for anyone else it is a locked row that says who can change it.
 * - An event with no choice saved goes to the bell, and says so. A destination whose channel is not connected says
 *   it is not delivering, with a link to Channels.
 * - Auto's heartbeat reports go where "Heartbeat complete" is sent (D31): it is one of the events here, and there is
 *   no other place that picks where they go.
 */
import Link from 'next/link'
import { useMemo } from 'react'

import { SectionFrame, SideCard } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { StateChip } from '@/components/settings/parts/chips'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { settingsSectionHref } from '@/lib/settings/sections'
import { CONNECTED, DESTINATIONS_LINE, DESTINATIONS_TITLE, NOT_CONNECTED_WORD, OPEN_CHANNELS } from './copy'
import { EventCards } from './event-cards'
import type { NotificationDestination, NotificationEvents } from './notification-events'
import { SuggestionsCard } from './pause-suggestions-row'
import { useNotificationsRead } from './use-notifications-read'

const LOADING_CARDS: LoadingCards = { main: 3, side: 1 }
const CHANNELS_HREF = settingsSectionHref('channels')
const NO_AREAS: readonly DraftArea[] = []

function DestinationLine({ destination }: { readonly destination: NotificationDestination }) {
  return (
    <li className="flex items-center justify-between gap-3 text-[13px] text-foreground" data-testid={`destination-${destination.value}`}>
      <span>{destination.label}</span>
      <StateChip tone={destination.connected ? 'resting' : 'warning'}>
        {destination.connected ? CONNECTED : NOT_CONNECTED_WORD}
      </StateChip>
    </li>
  )
}

/** The outside destinations and whether each delivers here; nothing in it takes part in Save. */
function DestinationsFacts({ destinations }: { readonly destinations: readonly NotificationDestination[] }) {
  const outside = destinations.filter((d) => d.outside)
  return (
    <SideCard title={DESTINATIONS_TITLE} testId="notification-destinations">
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{DESTINATIONS_LINE}</p>
      <ul className="m-0 flex list-none flex-col gap-2 p-0">
        {outside.map((d) => <DestinationLine key={d.value} destination={d} />)}
      </ul>
      <Link href={CHANNELS_HREF} className="text-[13px] font-medium text-foreground underline underline-offset-[3px]">
        {OPEN_CHANNELS}
      </Link>
    </SideCard>
  )
}

/** One area of the Save bar per group of events, in the server's order. */
function areasOf(events: NotificationEvents | undefined): readonly DraftArea[] {
  return events === undefined ? NO_AREAS : events.groups.map((group) => ({ id: group.id, label: group.label }))
}

export function NotificationsSection({ readOnly }: SectionBodyProps) {
  const notifications = useNotificationsRead()
  const { events, prefs } = notifications
  const areas = useMemo(() => areasOf(events), [events])
  const ready = events !== undefined && prefs !== undefined
  return (
    <SectionFrame
      section="notifications" areas={areas} readOnly={readOnly} read={notifications.read} loadingCards={LOADING_CARDS}
      main={ready ? (
        <>
          <EventCards events={events} prefs={prefs} readOnly={readOnly} onSave={notifications.saveRows} />
          <SuggestionsCard readOnly={readOnly} />
        </>
      ) : null}
      side={ready ? <DestinationsFacts destinations={events.destinations} /> : null}
    />
  )
}
