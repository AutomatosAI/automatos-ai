'use client'

/**
 * PRD-289 Wave 1 (US-108, §5.7) — the room_changed events the board stream tells the page (`automatos:room-changed`,
 * lib/live/route-frame.ts), routed against the room open on the page (lib/rooms/live.ts). The handler sees each event
 * that names a room; the page mounts the board stream itself (hooks/use-board-event-stream.ts).
 */
import { useEffect, useRef } from 'react'
import { ROOM_CHANGED_EVENT } from '@/lib/rooms/constants'
import { routeRoomEvent, type RoomEventRoute } from '@/lib/rooms/live'

export function useRoomEvents(openRoomId: string | null, onRoute: (route: RoomEventRoute) => void): void {
  const handler = useRef(onRoute)
  const open = useRef(openRoomId)
  handler.current = onRoute
  open.current = openRoomId

  useEffect(() => {
    if (typeof window === 'undefined') return
    const listen = (event: Event) => {
      const route = routeRoomEvent((event as CustomEvent).detail, open.current)
      if (route) handler.current(route)
    }
    window.addEventListener(ROOM_CHANGED_EVENT, listen)
    return () => window.removeEventListener(ROOM_CHANGED_EVENT, listen)
  }, [])
}
