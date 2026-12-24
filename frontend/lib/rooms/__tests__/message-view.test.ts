/**
 * PRD-289 Wave 1 (US-108) — the message view model: a person's or an agent's message names its author and kind; a
 * message with no author is a former member's; exactly `[{type: "removed"}]` is a muted removed line with no author;
 * a reply names the message it answers when it is loaded, and says only that it answers one when it is not.
 */
import { describe, expect, it } from 'vitest'

import { FORMER_MEMBER, REMOVED_MESSAGE } from '../constants'
import { isRemoved, messageText, replyPreview, toMessageViews, type ShownMessage } from '../message-view'

function message(id: string, overrides: Partial<ShownMessage> = {}): ShownMessage {
  return {
    id,
    role: 'user',
    author: { type: 'user', id: 1, name: 'Ada' },
    mentions: [],
    replyTo: null,
    parts: [{ type: 'text', text: `text of ${id}` }],
    createdAt: '2026-12-02T10:00:00+00:00',
    ...overrides,
  }
}

describe('toMessageViews', () => {
  it('names a person, carries authorId/authorType, and says the message is mine when its author is me', () => {
    const [view] = toMessageViews([message('m1')], 1)
    expect(view).toMatchObject({
      authorId: 1,
      authorType: 'user',
      authorName: 'Ada',
      authorKind: 'person',
      mine: true,
      removed: false,
      text: 'text of m1',
    })
    expect(toMessageViews([message('m1')], 2)[0].mine).toBe(false)
    expect(toMessageViews([message('m1')], null)[0].mine).toBe(false)
  })

  it('names an agent as an agent with authorId/authorType, never as mine', () => {
    const [view] = toMessageViews([message('m1', { role: 'assistant', author: { type: 'agent', id: 1, name: 'Auto' } })], 1)
    expect(view).toMatchObject({ authorId: 1, authorType: 'agent', authorName: 'Auto', authorKind: 'agent', mine: false })
  })

  it('shows a message with no author as a former member’s with null authorId/authorType', () => {
    const [view] = toMessageViews([message('m1', { author: null })], 1)
    expect(view).toMatchObject({
      authorId: null,
      authorType: null,
      authorName: FORMER_MEMBER,
      authorKind: 'former',
      mine: false,
      text: 'text of m1',
    })
  })

  it('shows exactly [{type: "removed"}] as the removed line, with no author', () => {
    const [view] = toMessageViews([message('m1', { parts: [{ type: 'removed' }] })], 1)
    expect(view).toMatchObject({
      removed: true,
      authorId: null,
      authorType: null,
      authorName: null,
      authorKind: null,
      mine: false,
      text: REMOVED_MESSAGE,
      replyTo: null,
    })
  })

  it('is not removed when a removed part sits beside others', () => {
    expect(isRemoved([{ type: 'removed' }, { type: 'text', text: 'x' }])).toBe(false)
    expect(isRemoved([])).toBe(false)
  })

  it('resolves the message a reply answers, when it is loaded', () => {
    const views = toMessageViews([
      message('m1'),
      message('m2', { author: { type: 'agent', id: 7, name: 'Auto' }, replyTo: 'm1' }),
      message('m3', { replyTo: 'gone' }),
    ], 1)
    expect(views[1].replyTo).toEqual({ id: 'm1', authorName: 'Ada', preview: 'text of m1' })
    expect(views[2].replyTo).toEqual({ id: 'gone', authorName: null, preview: null })
    expect(views[0].replyTo).toBeNull()
  })

  it('says a reply answers a removed message without quoting it', () => {
    const views = toMessageViews([message('m1', { parts: [{ type: 'removed' }] }), message('m2', { replyTo: 'm1' })], null)
    expect(views[1].replyTo).toEqual({ id: 'm1', authorName: null, preview: REMOVED_MESSAGE })
  })

  it('carries pending', () => {
    expect(toMessageViews([message('m1', { pending: true })], null)[0].pending).toBe(true)
    expect(toMessageViews([message('m1')], null)[0].pending).toBe(false)
  })
})

describe('messageText', () => {
  it('joins the text parts, skipping parts with no text', () => {
    expect(messageText([{ type: 'text', text: 'one' }, { type: 'removed' }, { type: 'text', text: 'two' }])).toBe('one\n\ntwo')
  })
})

describe('replyPreview', () => {
  it('flattens whitespace and truncates long text with an ellipsis', () => {
    expect(replyPreview('  line one\n\nline two  ')).toBe('line one line two')
    const long = 'a'.repeat(120)
    expect(replyPreview(long)).toHaveLength(80)
    expect(replyPreview(long).endsWith('…')).toBe(true)
  })
})

describe('toMessageViews, called again on every chunk of a reply', () => {
  const answer = (parts: ShownMessage['parts']) =>
    message('m3', { author: { type: 'agent', id: 7, name: 'Auto' }, replyTo: 'm1', pending: true, parts })

  it('hands back the same view for a message that did not change', () => {
    const saved = [message('m1'), message('m2', { replyTo: 'm1' })]
    const before = toMessageViews([...saved, answer([{ type: 'text', text: 'Two' }])], 1)
    const after = toMessageViews([...saved, answer([{ type: 'text', text: 'Two things' }])], 1)
    expect(after[0]).toBe(before[0])
    expect(after[1]).toBe(before[1])
    expect(after[2].text).toBe('Two things')
  })

  it('makes the view again when the person, or the message it answers, is another one', () => {
    const asked = message('m1')
    const reply = message('m2', { replyTo: 'm1' })
    expect(toMessageViews([asked, reply], null)[1]).toMatchObject({ mine: false, replyTo: { preview: 'text of m1' } })
    expect(toMessageViews([asked, reply], 1)[1].mine).toBe(true)

    const removed = message('m1', { parts: [{ type: 'removed' }] })
    expect(toMessageViews([removed, reply], 1)[1].replyTo).toEqual({ id: 'm1', authorName: null, preview: REMOVED_MESSAGE })
    expect(toMessageViews([reply], 1)[0].replyTo).toEqual({ id: 'm1', authorName: null, preview: null })
  })
})
