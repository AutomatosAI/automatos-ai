'use client'

/**
 * PRD-293 US-113, US-403 — one event on Settings → Notifications: its label and line, where it goes, and whether
 * it is on. A change is a choice held in the section's draft until Save.
 *
 * - An event nobody has set says so: it goes to the bell (the dispatcher's default, D16), drawn as In-app and on.
 * - A chosen outside destination with no connected channel says, in words, that it is not delivering and where the
 *   notice goes instead, with a link to Channels. An outside destination that is not connected cannot be picked,
 *   unless it is the one chosen.
 * - An event for the whole workspace carries a chip saying so (D36). Only an owner or admin changes it (the server
 *   refuses anyone else): for everyone else it is a locked row, its choice as text, saying who can change it.
 */
import Link from 'next/link'

import { StateChip } from '@/components/settings/parts/chips'
import { OFF, ON } from '@/components/settings/parts/parts-copy'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { settingsSectionHref } from '@/lib/settings/sections'
import {
  CONNECT_IN_CHANNELS, FOR_THE_WORKSPACE, MANAGER_CHANGES_IT, NOT_CONNECTED, NOT_SET_LINE,
  alsoGoesToLine, choiceWords, destinationName, notDeliveringLine, switchName,
} from './copy'
import { destinationLabelOf } from './notification-events'
import type { NotificationDestination, NotificationEvent, RowChange, RowState } from './notification-events'

const CHANNELS_HREF = settingsSectionHref('channels')
const LINE_CLASS = 'm-0 text-[12.5px] leading-normal'

export interface EventRowProps {
  readonly event: NotificationEvent
  /** What the event shows: saved, or the person's unsaved choice. */
  readonly state: RowState
  readonly destinations: readonly NotificationDestination[]
  /** An event for the whole workspace, and the person is not an owner or admin. */
  readonly locked: boolean
  /** The whole section is read-only. */
  readonly readOnly: boolean
  readonly onChange: (change: RowChange) => void
}

function DestinationOption({ destination, current }: { readonly destination: NotificationDestination; readonly current: string }) {
  const unavailable = destination.outside && !destination.connected
  return (
    <SelectItem value={destination.value} disabled={unavailable && destination.value !== current}>
      {unavailable ? `${destination.label} ${NOT_CONNECTED}` : destination.label}
    </SelectItem>
  )
}

type ControlProps = Pick<EventRowProps, 'event' | 'state' | 'destinations' | 'onChange'>

/** Where the event goes, and the switch that turns it on or off. */
function EventControl({ event, state, destinations, onChange }: ControlProps) {
  return (
    <>
      <Select value={state.destination} onValueChange={(destination) => onChange({ destination, enabled: state.enabled })}>
        <SelectTrigger className="h-9 w-44 text-[13px]" aria-label={destinationName(event.label)}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {destinations.map((d) => <DestinationOption key={d.value} destination={d} current={state.destination} />)}
        </SelectContent>
      </Select>
      <span className="min-w-[22px] text-right text-[12.5px] font-medium text-foreground">{state.enabled ? ON : OFF}</span>
      <Switch
        checked={state.enabled}
        onCheckedChange={(enabled) => onChange({ destination: state.destination, enabled })}
        aria-label={switchName(event.label)}
        className="data-[state=checked]:bg-success"
      />
    </>
  )
}

/** Under the row: not set, not delivering (with the way to fix it), and where else a stored row sends it. */
function StateLines({ state, destinations }: Pick<EventRowProps, 'state' | 'destinations'>) {
  if (state.chosen && state.notDelivering === null && state.alsoTo.length === 0) return null
  return (
    <div className="flex flex-col gap-1">
      {!state.chosen && <p className={`${LINE_CLASS} text-muted-foreground`}>{NOT_SET_LINE}</p>}
      {state.notDelivering && (
        <p role="status" className={`${LINE_CLASS} text-destructive`}>
          {notDeliveringLine(state.notDelivering.label)}{' '}
          <Link href={CHANNELS_HREF} className="font-medium text-foreground underline underline-offset-[3px]">
            {CONNECT_IN_CHANNELS}
          </Link>
        </p>
      )}
      {state.alsoTo.length > 0 && (
        <p className={`${LINE_CLASS} text-muted-foreground`}>
          {alsoGoesToLine(state.alsoTo.map((value) => destinationLabelOf(destinations, value)))}
        </p>
      )}
    </div>
  )
}

export function EventRow({ event, state, destinations, locked, readOnly, onChange }: EventRowProps) {
  const chip = event.scope === 'workspace' ? <StateChip tone="info">{FOR_THE_WORKSPACE}</StateChip> : undefined
  return (
    <SettingRow
      label={event.label} help={event.description} marks={chip} testId={`notification-pref-${event.event_type}`}
      readOnly={readOnly || locked} lockedReason={locked ? MANAGER_CHANGES_IT : undefined}
      value={choiceWords(destinationLabelOf(destinations, state.destination), state.enabled)}
      control={<EventControl event={event} state={state} destinations={destinations} onChange={onChange} />}
    >
      <StateLines state={state} destinations={destinations} />
    </SettingRow>
  )
}
