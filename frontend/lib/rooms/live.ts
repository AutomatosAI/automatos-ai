/**
 * PRD-289 Wave 1 (US-108, §5.7) — what the Rooms page does with a room_changed event (`automatos:room-changed`, told
 * by lib/live/route-frame.ts). Its detail is `{workspace_id, chat_id, message_id, event}`: ids only, and no user. The
 * server sends a room's event to its members only (services/rooms/delivery.py), so nothing here filters by person.
 *
 * - the open room: ask for its newest messages and its read again (members, title, an agent answering), and the list;
 * - another room: refresh the list (its order and preview), and mark it unread when a message landed in it;
 * - anything else (no room named): nothing.
 */

export interface RoomChangedDetail {
  readonly chatId: string
  /** The message that landed; null when the room itself changed (renamed, its members). */
  readonly messageId: string | null
}

export type RoomEventRoute =
  | { readonly target: 'open-room'; readonly roomId: string; readonly messageId: string | null }
  | { readonly target: 'other-room'; readonly roomId: string; readonly unread: boolean }

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

/** The event's room and message, or null when it names no room. */
export function roomChangedDetail(detail: unknown): RoomChangedDetail | null {
  if (!isRecord(detail)) return null
  const chatId = detail.chat_id
  if (typeof chatId !== 'string' || !chatId) return null
  const messageId = typeof detail.message_id === 'string' && detail.message_id ? detail.message_id : null
  return { chatId, messageId }
}

/** Where one event goes, given the room open on the page (null when none is). */
export function routeRoomEvent(detail: unknown, openRoomId: string | null): RoomEventRoute | null {
  const changed = roomChangedDetail(detail)
  if (!changed) return null
  if (openRoomId !== null && changed.chatId === openRoomId) {
    return { target: 'open-room', roomId: changed.chatId, messageId: changed.messageId }
  }
  return { target: 'other-room', roomId: changed.chatId, unread: changed.messageId !== null }
}

/** The unread rooms after one event: a message in a room that is not open marks it. */
export function withUnread(unread: readonly string[], route: RoomEventRoute): readonly string[] {
  if (route.target !== 'other-room' || !route.unread || unread.includes(route.roomId)) return unread
  return [...unread, route.roomId]
}

/** The unread rooms once `roomId` is opened. */
export function withoutUnread(unread: readonly string[], roomId: string): readonly string[] {
  return unread.includes(roomId) ? unread.filter((id) => id !== roomId) : unread
}
