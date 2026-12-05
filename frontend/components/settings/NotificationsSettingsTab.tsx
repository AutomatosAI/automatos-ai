'use client'

/**
 * Notification preferences settings (PRD-128 US-009, PRD-293 US-113).
 *
 * The events come from the server's own list, in groups (GET /api/notification-preferences/events, D16), read
 * against the person's stored rows (GET /api/notification-preferences). An event with no row goes to the bell and
 * says so; a chosen Telegram, Slack or webhook destination with no connected channel says it is not delivering. A
 * change PUTs that one event's rows, its phone push switches kept. An event for the whole workspace says so, and only
 * an owner or admin changes it: for anyone else it is read-only. "Pause suggestions", the person's own, sits here too
 * (PRD-293 §4.2).
 *
 * The data layer (`notifications/notification-events.ts`, `notifications/use-notification-events.ts`) is shared with
 * the Notifications section that replaces this tab.
 */
import { useEffect, useState } from 'react'
import { Bell, Loader2 } from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import {
  useNotificationPreferences,
  useUpdateNotificationPreferences,
  type PreferenceRow,
} from '@/hooks/use-notifications-api'
import {
  LOAD_FAILED,
  NOTIFICATIONS_INTRO,
  NOTIFICATIONS_TITLE,
  SAVE_FAILED,
  SAVING,
  SUGGESTIONS_TITLE,
  UNKNOWN_ERROR,
} from './notifications/copy'
import { NotificationEventRow } from './notifications/notification-event-row'
import { rowStateOf, rowsForChange, type NotificationEvents, type RowChange } from './notifications/notification-events'
import { PauseSuggestionsRow } from './notifications/pause-suggestions-row'
import { useNotificationEvents } from './notifications/use-notification-events'

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : UNKNOWN_ERROR
}

type Overlay = Readonly<Record<string, readonly PreferenceRow[]>>

/**
 * The stored rows with the person's unsaved changes laid over them, so a change shows at once. The overlay is
 * dropped whenever the server's rows are read again, and an event's part of it when its save fails.
 */
function useShownRows(stored: readonly PreferenceRow[] | undefined) {
  const [changed, setChanged] = useState<Overlay>({})
  useEffect(() => {
    setChanged({})
  }, [stored])
  const base = stored ?? []
  const shown = Object.keys(changed).length === 0
    ? base
    : [...base.filter((row) => !(row.event_type in changed)), ...Object.values(changed).flat()]
  const lay = (eventType: string, rows: readonly PreferenceRow[]) => setChanged((now) => ({ ...now, [eventType]: rows }))
  const drop = (eventType: string) =>
    setChanged((now) => Object.fromEntries(Object.entries(now).filter(([key]) => key !== eventType)))
  return { shown, lay, drop }
}

function EventGroups({ events, prefs, onChange }: {
  readonly events: NotificationEvents
  readonly prefs: readonly PreferenceRow[]
  readonly onChange: (eventType: string, change: RowChange) => void
}) {
  return (
    <>
      {events.groups.map((group) => (
        <section key={group.id} aria-label={group.label} className="space-y-3">
          <h3 className="text-sm font-semibold text-foreground">{group.label}</h3>
          {group.events.map((event) => (
            <NotificationEventRow
              key={event.event_type}
              event={event}
              state={rowStateOf(event.event_type, prefs, events.destinations)}
              destinations={events.destinations}
              canChangeWorkspace={events.can_change_workspace}
              onChange={(change) => onChange(event.event_type, change)}
            />
          ))}
        </section>
      ))}
    </>
  )
}

function SuggestionsCard() {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{SUGGESTIONS_TITLE}</CardTitle>
      </CardHeader>
      <CardContent>
        <PauseSuggestionsRow />
      </CardContent>
    </Card>
  )
}

export function NotificationsSettingsTab() {
  const preferences = useNotificationPreferences()
  const events = useNotificationEvents()
  const updateMutation = useUpdateNotificationPreferences()
  const { shown, lay, drop } = useShownRows(preferences.data?.preferences)

  const handleChange = (eventType: string, change: RowChange) => {
    const rows = rowsForChange(shown, eventType, change)
    lay(eventType, rows)
    updateMutation.mutate(rows, { onError: () => drop(eventType) })
  }

  if (preferences.isLoading || events.isLoading) {
    return (
      <div className="flex items-center justify-center py-12">
        <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
      </div>
    )
  }

  if (preferences.isError || events.isError || events.data === undefined) {
    return (
      <Card>
        <CardContent className="pt-6">
          <p className="text-sm text-destructive">
            {LOAD_FAILED} {messageOf(preferences.error ?? events.error)}
          </p>
        </CardContent>
      </Card>
    )
  }

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Bell className="w-5 h-5" />
            <CardTitle>{NOTIFICATIONS_TITLE}</CardTitle>
            {updateMutation.isLoading && (
              <Badge variant="secondary" className="ml-2">
                {SAVING}
              </Badge>
            )}
          </div>
          <CardDescription>{NOTIFICATIONS_INTRO}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <EventGroups events={events.data} prefs={shown} onChange={handleChange} />
          {updateMutation.isError && (
            <p className="text-sm text-destructive">
              {SAVE_FAILED} {messageOf(updateMutation.error)}
            </p>
          )}
        </CardContent>
      </Card>
      <SuggestionsCard />
    </div>
  )
}

export default NotificationsSettingsTab
