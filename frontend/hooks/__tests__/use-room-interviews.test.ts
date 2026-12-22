/**
 * PRD-306 (D3) — an interview's answers sent on in a room: the agent that asked is mentioned, and so runs, only for a
 * person who may run agents. A workspace viewer's answers go as their message with no agent. A room viewer sends none.
 */
import { renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { FORMER_MEMBER } from '@/lib/rooms/constants'
import type { RoomMessageView } from '@/lib/rooms/message-view'
import { toMessageViews } from '@/lib/rooms/message-view'
import type { Room, RoomMessage } from '@/lib/rooms/types'
import { LOCKED_PART, MESSAGE_ID, PART } from '@/lib/chat/__tests__/grill-me-fixtures'
import { useRoomInterviews, type RoomInterviewsInput } from '../use-room-interviews'

const AGENT = { type: 'agent' as const, id: 7, name: 'Scout' }
const ROOM = {
  id: 'r1', members: [{ type: 'user', id: 5, name: 'Rita', role: 'member', addedAt: null }, { type: 'user', id: 6, name: 'Sam', role: 'member', addedAt: null }],
} as unknown as Room
const VIEW = { id: MESSAGE_ID, authorType: 'agent', authorId: 7 } as unknown as RoomMessageView

function interviews(over: Partial<RoomInterviewsInput> = {}) {
  const send = vi.fn(async () => ({ sent: true, error: null }))
  const input: RoomInterviewsInput = {
    room: ROOM, me: 5, members: [AGENT], send: { send, sending: false }, canPost: true, canMentionAgents: true,
    reloadLatest: vi.fn(async () => {}), ...over,
  }
  return { send, made: renderHook(() => useRoomInterviews(input)).result.current }
}

describe('sending the answers on', () => {
  it('mentions the agent that asked for a person who may run agents', async () => {
    const { send, made } = interviews()
    expect(await made.send?.(VIEW, 'My answers')).toBe(true)
    expect(send).toHaveBeenCalledWith({ text: 'My answers', mentions: [{ type: 'agent', id: 7 }], replyTo: MESSAGE_ID })
  })

  it('triggers no agent for a workspace viewer, or when the agent can no longer answer', async () => {
    for (const over of [{ canMentionAgents: false }, { members: [] }]) {
      const { send, made } = interviews(over)
      await made.send?.(VIEW, 'My answers')
      expect(send).toHaveBeenCalledWith(expect.objectContaining({ mentions: [] }))
    }
  })

  it('sends nothing while another message is going out, and offers a room viewer no way to answer', async () => {
    const busy = vi.fn()
    expect(await interviews({ send: { send: busy, sending: true } }).made.send?.(VIEW, 'My answers')).toBe(false)
    expect(busy).not.toHaveBeenCalled()
    expect(interviews({ canPost: false }).made.send).toBeUndefined()
  })
})

it('names who answered from the room’s members', () => {
  const { made } = interviews()
  expect(['user:5', 'user:6', 'user:9'].map(made.nameOf)).toEqual(['You', 'Sam', FORMER_MEMBER])
})

it('reads a card from an agent’s saved message only', () => {
  const message = (author: unknown, extra = {}) => ({
    id: MESSAGE_ID, role: 'assistant', author, mentions: [], replyTo: null, parts: [PART], createdAt: null, ...extra,
  }) as unknown as RoomMessage
  const cardIn = (shown: RoomMessage) => toMessageViews([shown], 5)[0].grillMe
  expect(cardIn(message(AGENT))?.locked).toBe(false)
  expect(cardIn(message(AGENT, { parts: [LOCKED_PART] }))?.answeredBy).toBe('user:5')
  expect(cardIn(message({ type: 'user', id: 5, name: 'Rita' }))).toBeUndefined()
  expect(cardIn(message(AGENT, { pending: true }))).toBeUndefined()
})
