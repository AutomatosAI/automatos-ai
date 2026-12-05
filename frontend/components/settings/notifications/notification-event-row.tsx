'use client'

/**
 * PRD-293 US-113 — one event on Settings → Notifications: its label and line, where it goes, and whether it is on.
 *
 * - An event nobody has set says so: it goes to the bell (the dispatcher's default), drawn as In-app and on.
 * - A chosen outside destination with no connected channel says, in words, that it is not delivering and where the
 *   notice goes instead. An outside destination that is not connected cannot be picked, unless it is the one chosen.
 * - An event for the whole workspace says so. Only an owner or admin changes it (the server refuses anyone else);
 *   for everyone else its controls are read-only and say who can change it.
 */
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import {
  DISABLED,
  ENABLED,
  FOR_THE_WORKSPACE,
  MANAGER_CHANGES_IT,
  NOT_CONNECTED,
  NOT_SET_LINE,
  alsoGoesToLine,
  notDeliveringLine,
} from './copy'
import type { NotificationDestination, NotificationEvent, RowChange, RowState } from './notification-events'

export interface NotificationEventRowProps {
  readonly event: NotificationEvent
  readonly state: RowState
  readonly destinations: readonly NotificationDestination[]
  /** Whether the caller may change a workspace event (an owner or admin). */
  readonly canChangeWorkspace: boolean
  readonly onChange: (change: RowChange) => void
}

function ScopeLines({ event, readOnly }: { readonly event: NotificationEvent; readonly readOnly: boolean }) {
  if (event.scope !== 'workspace') return null
  return (
    <p className="text-xs text-muted-foreground mt-1">
      {FOR_THE_WORKSPACE}
      {readOnly && ` ${MANAGER_CHANGES_IT}`}
    </p>
  )
}

function DestinationOption({ destination, current }: { readonly destination: NotificationDestination; readonly current: string }) {
  const unavailable = destination.outside && !destination.connected
  return (
    <SelectItem value={destination.value} disabled={unavailable && destination.value !== current}>
      {unavailable ? `${destination.label} ${NOT_CONNECTED}` : destination.label}
    </SelectItem>
  )
}

function StateLines({ state, destinations }: { readonly state: RowState; readonly destinations: readonly NotificationDestination[] }) {
  const labelOf = (value: string) => destinations.find((d) => d.value === value)?.label ?? value
  return (
    <>
      {!state.chosen && <p className="text-xs text-muted-foreground mt-1">{NOT_SET_LINE}</p>}
      {state.notDelivering && (
        <p role="status" className="text-xs text-destructive mt-1">
          {notDeliveringLine(state.notDelivering.label)}
        </p>
      )}
      {state.alsoTo.length > 0 && (
        <p className="text-xs text-muted-foreground mt-1">{alsoGoesToLine(state.alsoTo.map(labelOf))}</p>
      )}
    </>
  )
}

export function NotificationEventRow({
  event,
  state,
  destinations,
  canChangeWorkspace,
  onChange,
}: NotificationEventRowProps) {
  const readOnly = event.scope === 'workspace' && !canChangeWorkspace
  return (
    <div
      data-testid={`notification-pref-${event.event_type}`}
      className="flex flex-col gap-3 border rounded-lg p-4 md:flex-row md:items-center md:justify-between"
    >
      <div className="flex-1 min-w-0">
        <Label className="text-sm font-medium">{event.label}</Label>
        <p className="text-xs text-muted-foreground mt-1">{event.description}</p>
        <ScopeLines event={event} readOnly={readOnly} />
        <StateLines state={state} destinations={destinations} />
      </div>
      <div className="flex items-center gap-4">
        <Select
          value={state.destination}
          disabled={readOnly}
          onValueChange={(destination) => onChange({ destination, enabled: state.enabled })}
        >
          <SelectTrigger className="w-44" aria-label={`${event.label} destination`}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {destinations.map((d) => (
              <DestinationOption key={d.value} destination={d} current={state.destination} />
            ))}
          </SelectContent>
        </Select>
        <div className="flex items-center gap-2">
          <Switch
            checked={state.enabled}
            disabled={readOnly}
            onCheckedChange={(enabled) => onChange({ destination: state.destination, enabled })}
            aria-label={`${event.label} enabled`}
          />
          <span className="text-xs text-muted-foreground w-14">{state.enabled ? ENABLED : DISABLED}</span>
        </div>
      </div>
    </div>
  )
}
