/**
 * PRD-289 (US-108), PRD-291 §4.3 — one address for a room, used by the Rooms page and the agent page's rooms
 * and asks: `/rooms?room=<id>`, the id encoded; no room is the Rooms page.
 */
import { describe, expect, it } from 'vitest'

import { roomHref } from '../links'

describe('roomHref', () => {
  it('names the room in the Rooms page address, encoded', () => {
    expect(roomHref('r1')).toBe('/rooms?room=r1')
    expect(roomHref('room 1')).toBe('/rooms?room=room%201')
  })

  it('is the Rooms page itself for no room', () => {
    expect(roomHref(null)).toBe('/rooms')
    expect(roomHref('')).toBe('/rooms')
  })
})
