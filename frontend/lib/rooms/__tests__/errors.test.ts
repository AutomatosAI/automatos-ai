/**
 * PRD-289 Wave 1 (US-108) — a refused room call shows the backend's own sentence: a string `detail`, or the first
 * message of a validation list without pydantic's prefix; anything else, the caller's fallback.
 */
import { describe, expect, it } from 'vitest'

import { SIGNED_OUT_MESSAGE, detailSentence, isGone, roomErrorMessage } from '../errors'

function apiError(status: number, body: unknown): Error {
  return Object.assign(new Error('raw'), { status, body })
}

describe('roomErrorMessage', () => {
  it('shows the backend’s sentence', () => {
    expect(roomErrorMessage(apiError(403, { detail: 'Only this room’s owner, or someone who manages rooms, can do that.' }), 'x'))
      .toBe('Only this room’s owner, or someone who manages rooms, can do that.')
    expect(roomErrorMessage(apiError(422, { detail: [{ loc: ['body', 'title'], msg: 'Value error, A room needs a title.' }] }), 'x'))
      .toBe('A room needs a title.')
  })

  it('falls back when there is no sentence, and names a sign-out', () => {
    expect(roomErrorMessage(new Error('Failed to fetch'), 'Could not load the room.')).toBe('Could not load the room.')
    expect(roomErrorMessage(apiError(500, { detail: {} }), 'Could not load the room.')).toBe('Could not load the room.')
    expect(roomErrorMessage(new Error('HTTP 401: Unauthorized'), 'x')).toBe(SIGNED_OUT_MESSAGE)
  })

  it('reads a detail the same way for the stream’s refusal', () => {
    expect(detailSentence('  Room not found ')).toBe('Room not found')
    expect(detailSentence([{ nope: 1 }])).toBeNull()
    expect(detailSentence(null)).toBeNull()
  })
})

describe('isGone', () => {
  it('is true only for a 404', () => {
    expect(isGone(apiError(404, { detail: 'Room not found' }))).toBe(true)
    expect(isGone(apiError(403, { detail: 'No' }))).toBe(false)
    expect(isGone(new Error('Failed to fetch'))).toBe(false)
    expect(isGone(null)).toBe(false)
  })
})
