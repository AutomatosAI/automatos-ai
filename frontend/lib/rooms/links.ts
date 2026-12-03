/**
 * PRD-289 (US-108), PRD-291 §4.3 — a room's address on the Rooms page, `/rooms?room=<id>`: the one link the Rooms
 * page, the agent page's rooms (General) and its asks (Activity) all use. No room is the Rooms page itself.
 */
import { ROOM_PARAM, ROOMS_HREF } from './constants'

export function roomHref(roomId: string | null): string {
  return roomId ? `${ROOMS_HREF}?${ROOM_PARAM}=${encodeURIComponent(roomId)}` : ROOMS_HREF
}
