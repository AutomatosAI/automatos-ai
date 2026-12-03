/**
 * PRD-289 Wave 2 (D14, §5.7) — an ask's state changes arrive as room_changed with the ask's message id, and the page
 * asks for the newest messages again. The ask's row is already held; the refetched row has the same id and a new
 * `ask.state`, and it replaces the held one (never kept stale, never shown twice).
 */
import { describe, expect, it } from 'vitest'

import { EMPTY_MESSAGES, mergeMessages, withNewestPage } from '../messages-state'
import type { AskState, RoomMessage, RoomMessagesPage } from '../types'

function askRow(state: AskState, reason: string | null = null): RoomMessage {
  return {
    id: 'q1',
    role: 'assistant',
    author: { type: 'agent', id: 3, name: 'Scout' },
    mentions: [],
    replyTo: null,
    parts: [{ type: 'text', text: 'Which flights are late?' }],
    createdAt: '2026-12-03T10:00:00+00:00',
    ask: { id: 'a1', state, reason, to: { type: 'agent', id: 4, name: 'Ada' }, waits: true, replyMessageId: null },
  }
}

function page(messages: readonly RoomMessage[], hasMore = false): RoomMessagesPage {
  return { messages, hasMore, nextBefore: hasMore ? messages[0]?.id ?? null : null }
}

describe('a changed ask on the page', () => {
  it('is replaced by the refetched row with the same id', () => {
    const held = withNewestPage(EMPTY_MESSAGES, page([askRow('waiting')]))
    const refreshed = withNewestPage(held, page([askRow('timed_out', 'no_reply')]))
    expect(refreshed.messages).toHaveLength(1)
    expect(refreshed.messages[0].ask).toMatchObject({ state: 'timed_out', reason: 'no_reply' })
  })

  it('keeps its place among the messages around it', () => {
    const before: RoomMessage = { ...askRow('waiting'), id: 'm0', ask: null, author: { type: 'user', id: 1, name: 'Rita' }, createdAt: '2026-12-03T09:59:00+00:00' }
    const reply: RoomMessage = { ...askRow('waiting'), id: 'r1', ask: null, author: { type: 'agent', id: 4, name: 'Ada' }, replyTo: 'q1', createdAt: '2026-12-03T10:00:30+00:00' }
    const merged = mergeMessages([before, askRow('waiting')], [askRow('answered'), reply])
    expect(merged.map((message) => message.id)).toEqual(['m0', 'q1', 'r1'])
    expect(merged[1].ask?.state).toBe('answered')
  })
})
