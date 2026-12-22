/**
 * PRD-297 §5.3 (US-103) — `room` field parsing, display for members vs non-members, and omission from forms.
 */
import { describe, expect, it } from 'vitest'

import { A_ROOM, NO_VALUE, UNNAMED_ROOM } from '../labels'
import { isRoomValue, parseRecord, parseRecordField } from '../parse'
import type { RecordField } from '../types'
import { isFormField, roomText, shownValue } from '../values'

const ROOM_FIELD: RecordField = {
  name: 'room',
  label: 'Room',
  type: 'room',
  required: false,
  sensitive: false,
  choices: [],
  of: null,
}

describe('room field (PRD-297 US-103)', () => {
  it('parses a room field declaration and excludes it from edit forms', () => {
    const parsed = parseRecordField({ name: 'room', label: 'Room', type: 'room' })
    expect(parsed).toEqual(ROOM_FIELD)
    expect(isFormField(ROOM_FIELD)).toBe(false)
  })

  it('parses member and non-member room values on records', () => {
    expect(isRoomValue({ member: true, title: 'Payments outage' })).toBe(true)
    expect(isRoomValue({ member: false, title: null })).toBe(true)
    expect(isRoomValue({ member: true, title: 'Leak', id: 'uuid' })).toBe(false)

    const record = parseRecord({
      id: 'rec-1',
      type: 'incident',
      data: { title: 'Outage', room: { member: true, title: 'Payments outage' } },
      withheld: [],
      created_at: '2026-12-10T09:00:00Z',
      updated_at: '2026-12-10T09:00:00Z',
    })
    expect(record?.data.room).toEqual({ member: true, title: 'Payments outage' })
  })

  it('shows the room title to a member, a fallback for untitled rooms, and "A room" to non-members', () => {
    expect(roomText({ member: true, title: 'Payments outage' })).toBe('Payments outage')
    expect(roomText({ member: true, title: '   ' })).toBe(UNNAMED_ROOM)
    expect(roomText({ member: false, title: null })).toBe(A_ROOM)
    expect(shownValue(ROOM_FIELD, { member: true, title: 'Payments outage' })).toBe('Payments outage')
    expect(shownValue(ROOM_FIELD, { member: false, title: null })).toBe(A_ROOM)
    expect(shownValue(ROOM_FIELD, null)).toBe(NO_VALUE)
  })
})
