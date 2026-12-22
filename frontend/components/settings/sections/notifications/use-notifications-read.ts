'use client'

/**
 * PRD-293 US-113, US-403 — what Settings → Notifications reads and saves: the person's stored rows (GET
 * /api/notification-preferences) and the server's events and destinations (GET /api/notification-preferences/events),
 * read together as the section's first read, and the one PUT /api/notification-preferences that saves every changed
 * event at once.
 *
 * A refused PUT (403 for an event for the whole workspace) rejects, so the Save bar says the server's sentence and
 * the choices stay. A PUT that is made writes the rows it sent into the stored rows at once, so a saved choice never
 * shows its old value while the rows are read again.
 */
import { useCallback } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import {
  notificationQueryKeys,
  useNotificationPreferences,
  useUpdateNotificationPreferences,
} from '@/hooks/use-notifications-api'
import type { PreferenceListResponse, PreferenceRow } from '@/hooks/use-notifications-api'
import { FAILED_DETAIL } from './copy'
import { prefsAfterSave } from './notification-events'
import type { NotificationEvents } from './notification-events'
import { useNotificationEvents } from './use-notification-events'

export interface NotificationsRead {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly events: NotificationEvents | undefined
  readonly prefs: readonly PreferenceRow[] | undefined
  /** One PUT with every changed event's rows; rejects when the server refused it. */
  saveRows(rows: PreferenceRow[]): Promise<void>
}

export function useNotificationsRead(): NotificationsRead {
  const client = useQueryClient()
  const preferences = useNotificationPreferences()
  const events = useNotificationEvents()
  const { mutateAsync } = useUpdateNotificationPreferences()
  const saveRows = useCallback(async (rows: PreferenceRow[]) => {
    await mutateAsync(rows)
    client.setQueryData<PreferenceListResponse>(notificationQueryKeys.preferences, (stored) =>
      stored === undefined ? stored : { ...stored, preferences: prefsAfterSave(stored.preferences, rows) })
  }, [client, mutateAsync])
  return {
    read: sectionReadOf([preferences, events], FAILED_DETAIL),
    events: events.data,
    prefs: preferences.data?.preferences,
    saveRows,
  }
}
