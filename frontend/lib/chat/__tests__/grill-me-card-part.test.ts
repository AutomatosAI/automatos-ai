/**
 * PRD-306 — the `grill_me_card@1` part read off the wire: a card with the id of the message that holds it, or nothing.
 * A live frame says that id as `message_id`; a saved message's is its own.
 */
import { describe, expect, it } from 'vitest'
import type { ChatMessage } from '@/types'
import { grillMeCardOfPart, grillMeCardOfParts } from '../grill-me-card-part'
import { grillMeCardOfMessage, liveTurnPartsFromToolData, withTurnPartsOnTheReply } from '../turn-parts'
import { ANSWERS, cardOf, LOCKED_PART, MESSAGE_ID, PART } from './grill-me-fixtures'

const [FIRST, SECOND] = PART.questions

describe('reading an interview part', () => {
  it('reads an open card and an answered one', () => {
    expect(cardOf(PART)).toMatchObject({ cardId: 'gm_0a1b2c3d', messageId: MESSAGE_ID, locked: false, answers: [], answeredBy: null })
    const locked = cardOf(LOCKED_PART)
    expect(locked).toMatchObject({ locked: true, answeredBy: 'user:5' })
    expect(locked.answers[1].selectedOptionIds).toEqual(['email', 'chat'])
  })

  it.each([
    ['another part', { ...PART, type: 'text' }],
    ['a card id that is a path', { ...PART, card_id: '../../x' }],
    ['no title', { ...PART, title: ' ' }],
    ['a title past the bound', { ...PART, title: 't'.repeat(161) }],
    ['no questions', { ...PART, questions: [] }],
    ['a question asked twice', { ...PART, questions: [FIRST, FIRST] }],
    ['one option', { ...PART, questions: [{ ...FIRST, options: FIRST.options.slice(0, 1) }, SECOND] }],
    ['a lock with no answers', { ...LOCKED_PART, answers: null }],
    ['a lock with a missing answer', { ...LOCKED_PART, answers: ANSWERS.slice(0, 1) }],
    ['an answer the question does not offer', { ...LOCKED_PART, answers: [{ ...ANSWERS[0], selected_option_ids: ['nope'] }, ANSWERS[1]] }],
    ['nothing', null],
  ])('leaves out %s', (_name, part) => {
    expect(grillMeCardOfPart(part, MESSAGE_ID)).toBeUndefined()
  })

  it('leaves out a card with no saved message to answer', () => {
    expect(grillMeCardOfParts([PART], undefined)).toBeUndefined()
    expect(grillMeCardOfParts([PART], 'msg-1')).toBeUndefined()
  })
})

describe('an interview on a reply', () => {
  const reply = { id: 'client-made', role: 'assistant', parts: [] } as unknown as ChatMessage

  it('goes on the live reply with the id its frame says', () => {
    const live = liveTurnPartsFromToolData({ type: 'tool-data', data: { turn_parts: [PART], message_id: MESSAGE_ID } })
    const [shown] = withTurnPartsOnTheReply([reply], live ?? {})
    expect(grillMeCardOfMessage(shown)).toEqual(cardOf(PART))
    expect(liveTurnPartsFromToolData({ type: 'tool-data', data: { turn_parts: [PART] } })).toBeUndefined()
  })

  it('is read from a saved reply under its own id, and never from a person’s message', () => {
    const saved = { id: MESSAGE_ID, role: 'assistant', parts: [{ type: 'text', text: 'Two decisions.' }, LOCKED_PART] } as unknown as ChatMessage
    expect(grillMeCardOfMessage(saved)).toEqual(cardOf(LOCKED_PART))
    expect(grillMeCardOfMessage({ ...saved, role: 'user' } as ChatMessage)).toBeUndefined()
  })
})
