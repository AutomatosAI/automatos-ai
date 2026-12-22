'use client'

/**
 * PRD-293 US-113 (D16) — GET /api/notification-preferences/events: the events Settings → Notifications offers, in
 * groups, and which destinations deliver in this workspace. Its key sits under the preferences' key, so a saved
 * change (which refreshes the preferences) reads the destinations again too.
 */
import { useQuery } from '@tanstack/react-query'
import { notificationQueryKeys } from '@/hooks/use-notifications-api'
import { apiClient } from '@/lib/api-client'
import { notificationEventsOf, type NotificationEvents } from './notification-events'

const EVENTS_PATH = '/api/notification-preferences/events'
const EVENTS_STALE_MS = 30_000

export function useNotificationEvents() {
  return useQuery<NotificationEvents>({
    queryKey: [...notificationQueryKeys.preferences, 'events'],
    queryFn: async () => notificationEventsOf(await apiClient.request<unknown>(EVENTS_PATH)),
    staleTime: EVENTS_STALE_MS,
  })
}
