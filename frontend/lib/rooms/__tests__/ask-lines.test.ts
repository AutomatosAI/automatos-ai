/**
 * PRD-289 Wave 2 (D14, US-205) — asks between agents in the view model. A message with an `ask` is one line: who
 * asked whom and the state, with a reason in plain words only for a refused or timed-out ask whose code is known. An
 * agent's saved reply to an ask on the page is the answer's line; a reply whose ask is not loaded, a person's message,
 * and a message with no `ask` field (an older answer) stay ordinary messages, as in Wave 1.
 */
import { describe, expect, it } from 'vitest'

import { ASK_REASONS, ASK_STATE_LABELS, askReason, askStateLabel } from '../ask-copy'
import { FORMER_MEMBER, REMOVED_MESSAGE } from '../constants'
import { toMessageViews, type ShownMessage } from '../message-view'
import type { AskState, RoomAsk } from '../types'

const SCOUT = { type: 'agent' as const, id: 3, name: 'Scout' }
const ADA = { type: 'agent' as const, id: 4, name: 'Ada' }
const AUTO = { type: 'agent' as const, id: 5, name: 'Auto' }

function message(id: string, overrides: Partial<ShownMessage> = {}): ShownMessage {
  return {
    id,
    role: 'user',
    author: { type: 'user', id: 1, name: 'Rita' },
    mentions: [],
    replyTo: null,
    parts: [{ type: 'text', text: `text of ${id}` }],
    createdAt: '2026-12-03T10:00:00+00:00',
    ...overrides,
  }
}

function ask(state: AskState, reason: string | null = null): RoomAsk {
  return { id: 'a1', state, reason, to: ADA, waits: false, replyMessageId: null }
}

function askMessage(id: string, state: AskState, reason: string | null = null): ShownMessage {
  return message(id, { role: 'assistant', author: SCOUT, ask: ask(state, reason), parts: [{ type: 'text', text: 'Which flights are late?' }] })
}

const STATES: [AskState, string, boolean][] = [
  ['waiting', 'waiting', true],
  ['answered', 'answered', false],
  ['refused', 'refused', false],
  ['timed_out', 'timed out', false],
]

describe('an ask’s line', () => {
  it.each(STATES)('reads who asked whom and the state when %s', (state, label, waiting) => {
    const [view] = toMessageViews([askMessage('q1', state)], 1)
    expect(view.kind).toBe('ask')
    expect(view.line).toEqual({ sentence: 'Scout asked Ada', state, stateLabel: label, reason: null, waiting })
    expect(view.text).toBe('Which flights are late?')
    expect(view.mine).toBe(false)
  })

  it('gives a refused or timed-out ask’s known reason in plain words', () => {
    const refused = toMessageViews([askMessage('q1', 'refused', 'hop_limit')], null)[0]
    const timedOut = toMessageViews([askMessage('q2', 'timed_out', 'no_reply')], null)[0]
    expect(refused.line?.reason).toBe(ASK_REASONS.get('hop_limit'))
    expect(timedOut.line?.reason).toBe(ASK_REASONS.get('no_reply'))
  })

  it('shows no reason for an unknown code, and none on a waiting or answered ask', () => {
    expect(toMessageViews([askMessage('q1', 'refused', 'some_new_code')], null)[0].line?.reason).toBeNull()
    expect(toMessageViews([askMessage('q1', 'answered', 'hop_limit')], null)[0].line?.reason).toBeNull()
    expect(toMessageViews([askMessage('q1', 'waiting', 'hop_limit')], null)[0].line?.reason).toBeNull()
  })

  it('names an asker that is gone as the page names a former member', () => {
    const [view] = toMessageViews([message('q1', { author: null, ask: ask('waiting') })], null)
    expect(view.line?.sentence).toBe(`${FORMER_MEMBER} asked Ada`)
  })
})

describe('an ordinary message', () => {
  it('is unchanged with no ask field (an older answer) and with ask null', () => {
    const older = message('m1')
    expect('ask' in older).toBe(false)
    const [view] = toMessageViews([older], 1)
    expect(view).toMatchObject({ kind: 'message', line: null, authorName: 'Rita', authorKind: 'person', mine: true, text: 'text of m1', replyTo: null })
    expect(toMessageViews([message('m1', { ask: null })], 1)[0]).toEqual(view)
  })

  it('keeps an agent’s reply to a person as an ordinary reply', () => {
    const views = toMessageViews([message('m1'), message('m2', { role: 'assistant', author: ADA, replyTo: 'm1' })], 1)
    expect(views[1]).toMatchObject({ kind: 'message', line: null, authorKind: 'agent' })
    expect(views[1].replyTo).toEqual({ id: 'm1', authorName: 'Rita', preview: 'text of m1' })
  })

  it('keeps a removed message removed, even when it was an ask', () => {
    const [view] = toMessageViews([message('q1', { author: SCOUT, ask: ask('waiting'), parts: [{ type: 'removed' }] })], null)
    expect(view).toMatchObject({ removed: true, text: REMOVED_MESSAGE, kind: 'message', line: null })
  })
})

describe('the answer to an ask', () => {
  it('is one line when its ask is on the page', () => {
    const views = toMessageViews([
      askMessage('q1', 'answered'),
      message('r1', { role: 'assistant', author: ADA, replyTo: 'q1', parts: [{ type: 'text', text: 'Two of them.' }] }),
    ], 1)
    expect(views[1].kind).toBe('answer')
    expect(views[1].line).toEqual({ sentence: 'Ada answered Scout', state: null, stateLabel: null, reason: null, waiting: false })
    expect(views[1].text).toBe('Two of them.')
  })

  it('reads "replied to" for a note on a refused or timed-out ask', () => {
    const views = toMessageViews([
      askMessage('q1', 'timed_out'),
      message('n1', { role: 'assistant', author: AUTO, replyTo: 'q1', parts: [{ type: 'text', text: 'Ada did not answer in time.' }] }),
    ], 1)
    expect(views[1].kind).toBe('answer')
    expect(views[1].line?.sentence).toBe('Auto replied to Scout')
  })

  it('is an ordinary reply when its ask is not on the page', () => {
    const [view] = toMessageViews([message('r1', { role: 'assistant', author: ADA, replyTo: 'q-not-loaded' })], 1)
    expect(view).toMatchObject({ kind: 'message', line: null, authorKind: 'agent' })
    expect(view.replyTo).toEqual({ id: 'q-not-loaded', authorName: null, preview: null })
  })

  it('is never a person’s message, nor a pending reply', () => {
    const views = toMessageViews([
      askMessage('q1', 'waiting'),
      message('p1', { replyTo: 'q1' }),
      message('pending:reply:0:4', { role: 'assistant', author: ADA, replyTo: 'q1', pending: true }),
    ], 1)
    expect(views[1]).toMatchObject({ kind: 'message', line: null, authorKind: 'person' })
    expect(views[2]).toMatchObject({ kind: 'message', line: null, pending: true })
  })
})

describe('ask copy', () => {
  it('labels the four states and no other', () => {
    expect(Object.values(ASK_STATE_LABELS)).toEqual(['waiting', 'answered', 'refused', 'timed out'])
    expect(askStateLabel('timed_out')).toBe('timed out')
    expect(askStateLabel('constructor')).toBeNull()
    expect(askStateLabel('lost')).toBeNull()
  })

  it('gives a reason only for a known code on a refused or timed-out ask', () => {
    for (const [code, sentence] of ASK_REASONS) {
      expect(askReason('refused', code)).toBe(sentence)
      expect(askReason('timed_out', code)).toBe(sentence)
    }
    expect(askReason('refused', null)).toBeNull()
    expect(askReason('refused', 'toString')).toBeNull()
  })

  it('knows the seven codes the backend sets, each as a plain sentence', () => {
    expect([...ASK_REASONS.keys()]).toEqual([
      'hop_limit', 'chain_limit', 'not_in_room', 'agent_unavailable', 'no_reply', 'person_left', 'could_not_answer',
    ])
    expect(askReason('refused', 'person_left')).toBe('The person this was for can no longer post in this room.')
    expect(askReason('timed_out', 'could_not_answer')).toBe('The agent asked could not answer.')
  })
})
