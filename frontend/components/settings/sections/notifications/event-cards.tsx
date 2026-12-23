'use client'

/**
 * PRD-293 US-113, US-403 — the events, one card per group of the server's list, each event a row. Every choice is
 * one part of the section's draft: a change marks its card "Unsaved" and names it on the Save bar; Save sends every
 * changed event in one PUT, each with its phone push rows as they are; a refused save keeps the choices and the bar
 * says the server's sentence; Discard puts every event back. The cards start closed, each saying how many of its
 * events are not set or not delivering.
 */
import { useMemo, useState } from 'react'

import { OpenCloseAll, SettingsCard } from '@/components/settings/parts/settings-card'
import { useCardState } from '@/components/settings/parts/use-card-state'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import type { PreferenceRow } from '@/hooks/use-notifications-api'
import { EVENTS_PART_LABEL, groupSummary } from './copy'
import { EventRow } from './event-row'
import {
  NO_EDITS, changedGroupIds, isLockedFor, rowStateOf, rowsToSave, shownStateOf, withEdit,
} from './notification-events'
import type { NotificationEventGroup, NotificationEvents, RowChange, RowEdits, RowState } from './notification-events'

const EVENTS_PART_ID = 'notification-events'
/** Where the open cards are kept in this browser. */
const KEPT_AS = 'settings.notifications'

interface GroupCardProps {
  readonly group: NotificationEventGroup
  readonly events: NotificationEvents
  readonly prefs: readonly PreferenceRow[]
  readonly edits: RowEdits
  readonly unsaved: boolean
  readonly readOnly: boolean
  readonly opening: CardOpening
  readonly onChange: (eventType: string, change: RowChange, saved: RowState) => void
}

function GroupCard({ group, events, prefs, edits, unsaved, readOnly, opening, onChange }: GroupCardProps) {
  const rows = group.events.map((event) => {
    const saved = rowStateOf(event.event_type, prefs, events.destinations)
    return { event, saved, shown: shownStateOf(saved, edits[event.event_type], events.destinations) }
  })
  const notSet = rows.filter((row) => !row.shown.chosen).length
  const notDelivering = rows.filter((row) => row.shown.notDelivering !== null).length
  return (
    <SettingsCard
      title={group.label} summary={groupSummary(rows.length, notSet, notDelivering)} unsaved={unsaved}
      testId={`notification-group-${group.id}`} {...opening}
    >
      {rows.map(({ event, saved, shown }) => (
        <EventRow
          key={event.event_type} event={event} state={shown} destinations={events.destinations}
          locked={isLockedFor(event, events.can_change_workspace)} readOnly={readOnly}
          onChange={(change) => onChange(event.event_type, change, saved)}
        />
      ))}
    </SettingsCard>
  )
}

export interface EventCardsProps {
  /** The server's events and destinations, as read. */
  readonly events: NotificationEvents
  /** The stored rows, as read. */
  readonly prefs: readonly PreferenceRow[]
  readonly readOnly: boolean
  /** One PUT with every changed event's rows; rejects when the server refused it. */
  readonly onSave: (rows: PreferenceRow[]) => Promise<void>
}

export function EventCards({ events, prefs, readOnly, onSave }: EventCardsProps) {
  const [edits, setEdits] = useState<RowEdits>(NO_EDITS)
  const ids = useMemo(() => events.groups.map((group) => group.id), [events.groups])
  const cards = useCardState(ids, 'closed', KEPT_AS)
  const changed = changedGroupIds(events.groups, edits)
  useDraftPart({
    id: EVENTS_PART_ID,
    area: changed,
    label: EVENTS_PART_LABEL,
    dirty: changed.length > 0,
    save: async () => {
      const sent = edits
      await onSave(rowsToSave(prefs, sent))
      setEdits((now) => editsSinceSave(now, sent))
    },
    discard: () => setEdits(NO_EDITS),
  })
  const change = (eventType: string, next: RowChange, saved: RowState) =>
    setEdits((previous) => withEdit(previous, eventType, next, saved))
  return (
    <>
      <OpenCloseAll cards={cards} />
      {events.groups.map((group) => (
        <GroupCard
          key={group.id} group={group} events={events} prefs={prefs} edits={edits}
          unsaved={changed.includes(group.id)} readOnly={readOnly} opening={cards.bind(group.id)} onChange={change}
        />
      ))}
    </>
  )
}
