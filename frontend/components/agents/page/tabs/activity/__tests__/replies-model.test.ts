/**
 * PRD-291 US-307 (D24) — the replies' model and the paging the Activity tab's two rooms reads share: every reply of
 * the pages once, in order; a blank excerpt shows nothing; the next cursor only while a page says there is more; the
 * asks read keeps its own cache key, and the replies read has one of its own beside it.
 */
import { describe, expect, it } from 'vitest'

import type { AgentRepliesPage, AgentReply } from '@/lib/rooms/api'
import { agentAsksQueryKey } from '../use-agent-asks'
import { agentRoomPagesQueryKey, eachOnce, nextRoomPageCursor } from '../use-agent-room-pages'
import { hasExpandableReply, repliesOf, replyExcerpt, replyMessageView } from '../replies-model'

function reply(id: string, excerpt = 'Ten euros.'): AgentReply {
  return { id, room: { id: 'r1', title: 'Launch' }, createdAt: null, excerpt }
}

describe('the replies', () => {
  it('lists every page in order, each reply once', () => {
    const pages: AgentRepliesPage[] = [
      { replies: [reply('a'), reply('b')], hasMore: true, nextBefore: 'b' },
      { replies: [reply('b'), reply('c')], hasMore: false, nextBefore: null },
    ]
    expect(repliesOf(pages).map((r) => r.id)).toEqual(['a', 'b', 'c'])
    expect(repliesOf([])).toEqual([])
  })

  it('shows the excerpt, and nothing for a blank one', () => {
    expect(replyExcerpt(reply('a', '  Ten euros. '))).toBe('Ten euros.')
    expect(replyExcerpt(reply('a', '   '))).toBeNull()
  })

  it('builds a message view from parts and falls back to excerpt when parts are absent', () => {
    const withParts = replyMessageView({
      ...reply('p1', 'Short...'),
      parts: [
        { type: 'reasoning', reasoning: 'Checked data.' },
        { type: 'text', text: '**Full** reply.' },
      ],
    })
    expect(withParts.reasoning).toBe('Checked data.')
    expect(withParts.text).toBe('**Full** reply.')

    const fallback = replyMessageView(reply('p2', 'Excerpt only.'))
    expect(fallback.text).toBe('Excerpt only.')
    expect(fallback.reasoning).toBe('')

    const nonArrayParts = replyMessageView({
      ...reply('p3', 'Safe fallback.'),
      parts: 'bad' as unknown as AgentReply['parts'],
    })
    expect(nonArrayParts.text).toBe('Safe fallback.')
  })

  it('only marks replies with renderable content as expandable', () => {
    expect(hasExpandableReply(reply('e1', '   '))).toBe(false)
    expect(hasExpandableReply({ ...reply('e2', ''), parts: [{ type: 'removed' }, { type: 'picture' }] })).toBe(false)
    expect(hasExpandableReply({ ...reply('e3', ''), parts: [{ type: 'reasoning', reasoning: 'Thought.' }] })).toBe(true)
    expect(hasExpandableReply({ ...reply('e4', ''), parts: [{ type: 'receipts', receipts: [] }] })).toBe(true)
    expect(hasExpandableReply(reply('e5', 'Hello.'))).toBe(true)
  })
})

describe('the shared paging', () => {
  it('gives the next cursor only while a page says there is more', () => {
    expect(nextRoomPageCursor({ hasMore: true, nextBefore: 'b' })).toBe('b')
    expect(nextRoomPageCursor({ hasMore: true, nextBefore: null })).toBeUndefined()
    expect(nextRoomPageCursor({ hasMore: false, nextBefore: 'b' })).toBeUndefined()
  })

  it('keeps each row once, the first time it comes', () => {
    expect(eachOnce([{ id: 'a' }, { id: 'b' }, { id: 'a' }]).map((row) => row.id)).toEqual(['a', 'b'])
  })

  it('keeps the asks cache key and gives the replies one of their own', () => {
    expect(agentAsksQueryKey(12)).toEqual(['rooms', 'asks', 12])
    expect(agentRoomPagesQueryKey('replies', 12)).toEqual(['rooms', 'replies', 12])
  })
})
