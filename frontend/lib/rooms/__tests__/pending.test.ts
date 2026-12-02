/**
 * PRD-289 Wave 1 (US-108, §5.7) — pending to saved without duplicates. The person's message and each agent's reply
 * show at once; once the saved rows are among the messages held (a room_changed refetch during the stream, or the
 * refetch when it ends), each pending one gives way to its saved row and nothing shows twice. The newest-page refresh
 * merges by id, so the same room_changed arriving again adds nothing.
 */
import { describe, expect, it } from 'vitest'

import { EMPTY_MESSAGES, mergeMessages, withNewestPage, withOlderPage } from '../messages-state'
import { PENDING_PREFIX, withPending, type PendingOwn } from '../pending'
import type { RoomTurn } from '../post-message'
import type { RoomMessage } from '../types'

const ME = 1
const SENT_AT = '2026-12-02T10:00:00.000Z'

function saved(id: string, overrides: Partial<RoomMessage> = {}): RoomMessage {
  return {
    id,
    role: 'user',
    author: { type: 'user', id: ME, name: 'Ada' },
    mentions: [],
    replyTo: null,
    parts: [{ type: 'text', text: `text ${id}` }],
    createdAt: '2026-12-02T09:00:00+00:00',
    ...overrides,
  }
}

const OWN: PendingOwn = { key: 'k1', text: 'hello @Auto', savedId: null, sentAt: SENT_AT, replyTo: null, heldIds: [] }
const TURN: RoomTurn = { agentId: 7, agentName: 'Auto', replyTo: 'mine', text: 'Working on it' }
const AUTO_REPLY = saved('reply', {
  role: 'assistant',
  author: { type: 'agent', id: 7, name: 'Auto' },
  replyTo: 'mine',
  parts: [{ type: 'text', text: 'Done.' }],
  createdAt: '2026-12-02T10:00:05+00:00',
})
const MY_SAVED = saved('mine', { parts: [{ type: 'text', text: 'hello @Auto' }], createdAt: '2026-12-02T10:00:01+00:00' })

function ids(input: Parameters<typeof withPending>[0]): string[] {
  return withPending(input).map((message) => message.id)
}

describe('withPending', () => {
  it('shows the person’s message and each reply at once, marked pending', () => {
    const shown = withPending({ saved: [saved('m0')], own: OWN, turns: [TURN], me: ME, myName: 'Ada' })
    expect(shown.map((message) => message.pending === true)).toEqual([false, true, true])
    expect(shown[1]).toMatchObject({ author: { type: 'user', id: ME }, parts: [{ type: 'text', text: 'hello @Auto' }] })
    expect(shown[2]).toMatchObject({ author: { type: 'agent', id: 7, name: 'Auto' }, replyTo: 'mine', parts: [{ type: 'text', text: 'Working on it' }] })
    expect(shown[1].id.startsWith(PENDING_PREFIX)).toBe(true)
  })

  it('drops the person’s pending message once its saved row (by id) is held', () => {
    const own = { ...OWN, savedId: 'mine' }
    const before = withPending({ saved: [saved('m0')], own, turns: [], me: ME, myName: 'Ada' })
    expect(before.map((message) => [message.id, message.pending === true])).toEqual([['m0', false], ['mine', true]])
    const after = withPending({ saved: [saved('m0'), MY_SAVED], own, turns: [], me: ME, myName: 'Ada' })
    expect(after.map((message) => [message.id, message.pending === true])).toEqual([['m0', false], ['mine', false]])
  })

  it('before the id is known, matches a saved row by author and text that was not held when it was sent', () => {
    expect(ids({ saved: [MY_SAVED], own: OWN, turns: [], me: ME, myName: 'Ada' })).toEqual(['mine'])
    const same = saved('same', { parts: [{ type: 'text', text: 'hello @Auto' }], createdAt: '2026-12-02T09:59:50+00:00' })
    const again = { ...OWN, heldIds: ['same'] }
    expect(ids({ saved: [same], own: again, turns: [], me: ME, myName: 'Ada' })).toHaveLength(2)
    expect(ids({ saved: [same, MY_SAVED], own: again, turns: [], me: ME, myName: 'Ada' })).toEqual(['same', 'mine'])
  })

  it('drops a pending reply once the agent’s saved reply to the same message is held: no duplicate', () => {
    const own = { ...OWN, savedId: 'mine' }
    const during = ids({ saved: [MY_SAVED, AUTO_REPLY], own, turns: [TURN], me: ME, myName: 'Ada' })
    expect(during).toEqual(['mine', 'reply'])
  })

  it('keeps a second agent’s reply pending while only the first is saved', () => {
    const second: RoomTurn = { agentId: 9, agentName: 'Researcher', replyTo: 'mine', text: 'Looking' }
    const shown = withPending({ saved: [MY_SAVED, AUTO_REPLY], own: { ...OWN, savedId: 'mine' }, turns: [TURN, second], me: ME, myName: 'Ada' })
    expect(shown.map((message) => message.author?.name)).toEqual(['Ada', 'Auto', 'Researcher'])
    expect(shown[2].pending).toBe(true)
  })
})

describe('the messages held', () => {
  const page = (messages: RoomMessage[], hasMore = false, nextBefore: string | null = null) => ({ messages, hasMore, nextBefore })

  it('merges a newest-page refresh by id: the same event twice adds nothing, a changed row replaces its old one', () => {
    const first = withNewestPage(EMPTY_MESSAGES, page([saved('a'), saved('b', { createdAt: '2026-12-02T09:01:00+00:00' })], true, 'a'))
    const again = withNewestPage(first, page([saved('b', { createdAt: '2026-12-02T09:01:00+00:00' })]))
    expect(again.messages.map((message) => message.id)).toEqual(['a', 'b'])
    const erased = withNewestPage(again, page([saved('a', { parts: [{ type: 'removed' }] })]))
    expect(erased.messages.find((message) => message.id === 'a')?.parts).toEqual([{ type: 'removed' }])
    expect(erased.messages).toHaveLength(2)
  })

  it('keeps the oldest page’s cursor across refreshes, and moves it with each older page', () => {
    const first = withNewestPage(EMPTY_MESSAGES, page([saved('c', { createdAt: '2026-12-02T09:05:00+00:00' })], true, 'c'))
    expect(first).toMatchObject({ hasMore: true, nextBefore: 'c', loaded: true })
    const refreshed = withNewestPage(first, page([
      saved('c', { createdAt: '2026-12-02T09:05:00+00:00' }),
      saved('d', { createdAt: '2026-12-02T09:06:00+00:00' }),
    ], true, 'c'))
    expect(refreshed.nextBefore).toBe('c')
    const older = withOlderPage(refreshed, page([saved('a', { createdAt: '2026-12-02T08:00:00+00:00' })], false, null))
    expect(older.messages.map((message) => message.id)).toEqual(['a', 'c', 'd'])
    expect(older).toMatchObject({ hasMore: false, nextBefore: null })
  })

  describe('a refresh after a long absence', () => {
    const at = (minute: number) => `2026-12-02T09:${String(minute).padStart(2, '0')}:00+00:00`
    const held = withNewestPage(EMPTY_MESSAGES, page([saved('a', { createdAt: at(1) }), saved('b', { createdAt: at(2) })], true, 'a'))

    it('merges a full page that overlaps what is held, keeping the oldest cursor', () => {
      const next = withNewestPage(held, page([saved('b', { createdAt: at(2) }), saved('c', { createdAt: at(3) })], true, 'b'))
      expect(next.messages.map((message) => message.id)).toEqual(['a', 'b', 'c'])
      expect(next).toMatchObject({ hasMore: true, nextBefore: 'a' })
    })

    it('replaces what is held with a full page that shares nothing, and pages back from its cursor', () => {
      const next = withNewestPage(held, page([saved('x', { createdAt: at(40) }), saved('y', { createdAt: at(41) })], true, 'x'))
      expect(next.messages.map((message) => message.id)).toEqual(['x', 'y'])
      expect(next).toMatchObject({ hasMore: true, nextBefore: 'x', loaded: true })
      const back = withOlderPage(next, page([saved('w', { createdAt: at(39) })], true, 'w'))
      expect(back.messages.map((message) => message.id)).toEqual(['w', 'x', 'y'])
      expect(back.nextBefore).toBe('w')
    })

    it('merges a short page (the whole of what is new) even when it shares nothing', () => {
      const next = withNewestPage(held, page([saved('c', { createdAt: at(3) })], false, null))
      expect(next.messages.map((message) => message.id)).toEqual(['a', 'b', 'c'])
      expect(next).toMatchObject({ hasMore: true, nextBefore: 'a' })
    })

    it('keeps the person’s own pending message when the held messages are replaced', () => {
      const next = withNewestPage(held, page([saved('x', { createdAt: at(40) })], true, 'x'))
      const shown = withPending({ saved: next.messages, own: { ...OWN, heldIds: ['a', 'b'] }, turns: [], me: ME, myName: 'Ada' })
      expect(shown.map((message) => (message.pending ? 'pending' : message.id))).toEqual(['x', 'pending'])
    })
  })

  it('orders by time, keeping the server’s order on a tie', () => {
    const merged = mergeMessages([saved('x'), saved('y')], [saved('z', { createdAt: '2026-12-02T08:59:00+00:00' })])
    expect(merged.map((message) => message.id)).toEqual(['z', 'x', 'y'])
  })
})
