/**
 * PRD-289 Wave 1 (US-108, §5.7) — the room_changed routing: the open room's event refetches that room; another room's
 * refreshes the list and, when a message landed, marks it unread; an event that names no room does nothing. Nothing is
 * filtered by person: the detail carries no user, and the server sends it to members only.
 */
import { describe, expect, it } from 'vitest'

import { roomChangedDetail, routeRoomEvent, withUnread, withoutUnread } from '../live'

const MESSAGE = { workspace_id: 'ws-1', chat_id: 'room-1', message_id: 'm-1', event: 'room_changed' }
const CHANGE = { workspace_id: 'ws-1', chat_id: 'room-1', message_id: null, event: 'room_changed' }

describe('routeRoomEvent', () => {
  it('sends the open room’s event to the open room', () => {
    expect(routeRoomEvent(MESSAGE, 'room-1')).toEqual({ target: 'open-room', roomId: 'room-1', messageId: 'm-1' })
    expect(routeRoomEvent(CHANGE, 'room-1')).toEqual({ target: 'open-room', roomId: 'room-1', messageId: null })
  })

  it('sends another room’s event to the list, unread only when a message landed', () => {
    expect(routeRoomEvent(MESSAGE, 'room-2')).toEqual({ target: 'other-room', roomId: 'room-1', unread: true })
    expect(routeRoomEvent(MESSAGE, null)).toEqual({ target: 'other-room', roomId: 'room-1', unread: true })
    expect(routeRoomEvent(CHANGE, 'room-2')).toEqual({ target: 'other-room', roomId: 'room-1', unread: false })
  })

  it('ignores an event that names no room', () => {
    for (const detail of [null, undefined, 'room-1', [], {}, { chat_id: '' }, { chat_id: 7 }]) {
      expect(routeRoomEvent(detail, 'room-1')).toBeNull()
    }
  })

  it('reads no user from the detail: an event with a user_id routes the same', () => {
    expect(roomChangedDetail({ ...MESSAGE, user_id: 99 })).toEqual({ chatId: 'room-1', messageId: 'm-1' })
  })
})

describe('unread rooms', () => {
  it('marks another room once, never the open one, and clears on open', () => {
    const marked = withUnread([], { target: 'other-room', roomId: 'room-1', unread: true })
    expect(marked).toEqual(['room-1'])
    expect(withUnread(marked, { target: 'other-room', roomId: 'room-1', unread: true })).toBe(marked)
    expect(withUnread([], { target: 'other-room', roomId: 'room-1', unread: false })).toEqual([])
    expect(withUnread([], { target: 'open-room', roomId: 'room-1', messageId: 'm-1' })).toEqual([])
    expect(withoutUnread(marked, 'room-1')).toEqual([])
    expect(withoutUnread(marked, 'room-9')).toBe(marked)
  })
})
