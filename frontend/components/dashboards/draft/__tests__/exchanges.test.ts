/**
 * PRD-300, the "Tell Auto" bar (A2, A6, A7) — the sentences said about one unsaved version, as a list kept in the
 * browser: what a turn's end makes of a sentence (the two errors in the bar's words), which one the answer card
 * shows, "Earlier" newest first, and each one's fate in Earlier's words.
 */
import { describe, expect, it } from 'vitest'

import { WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { DESCRIBE_STOPPED, NOTHING_ADDED, NO_DRAFT, NO_DRAFT_MADE } from '@/lib/dashboards/labels'
import {
  AUTO_UNREACHABLE,
  FATE_WORDS,
  PROVIDER_DECLINED,
  STOPPED_NOTHING_CHANGED,
  keptTiles,
} from '@/lib/dashboards/labels-tell-auto'

import { cardOf, earlierOf, endOf, fateWords, keptOpen, openOf, patched, tileLabelOf, type Exchange } from '../exchanges'
import type { TurnEnd } from '../use-describe-turn'
import { DRAFT } from './draft-fixtures'

const TURN_SENTENCE = 'The agent could not finish this reply.'

function ended(outcome: TurnEnd['outcome'], words = ''): TurnEnd {
  return { outcome, chatId: 'chat-1', words }
}

function exchange(id: number, overrides: Partial<Exchange> = {}): Exchange {
  return {
    id,
    sentence: `sentence ${id}`,
    tileIds: [],
    fate: 'kept',
    words: null,
    after: null,
    failure: null,
    touched: 1,
    before: null,
    beforeDocument: null,
    dismissed: false,
    ...overrides,
  }
}

describe('what a turn makes of a sentence', () => {
  it('a draft is open until Keep or Undo, with Auto’s words when it said any', () => {
    expect(endOf(ended({ kind: 'drafted', draft: DRAFT }, 'Done.'), true)).toEqual({ fate: 'open', words: 'Done.', after: null, failure: null })
    expect(endOf(ended({ kind: 'drafted', draft: DRAFT }), true).words).toBeNull()
  })

  it('no draft: Auto’s words, then that nothing was added, or that no draft was made where there was none', () => {
    expect(endOf(ended({ kind: 'no_draft', sentence: NO_DRAFT }, 'Nothing can show that.'), true)).toEqual({
      fate: 'no_change',
      words: 'Nothing can show that.',
      after: NOTHING_ADDED,
      failure: null,
    })
    expect(endOf(ended({ kind: 'no_draft', sentence: NO_DRAFT }), false)).toMatchObject({ words: NO_DRAFT, after: NO_DRAFT_MADE })
  })

  it('Stop applies nothing, and says so', () => {
    expect(endOf(ended({ kind: 'stopped', sentence: DESCRIBE_STOPPED }), true)).toMatchObject({ fate: 'stopped', words: STOPPED_NOTHING_CHANGED })
  })

  it('says the two errors in the bar’s words, and any other failure in the turn’s own', () => {
    expect(endOf(ended({ kind: 'failed', sentence: TURN_SENTENCE, failure: 'unreachable' }), true)).toEqual({
      fate: 'failed',
      words: AUTO_UNREACHABLE,
      after: null,
      failure: 'unreachable',
    })
    expect(endOf(ended({ kind: 'failed', sentence: TURN_SENTENCE, failure: 'refused' }), true)).toEqual({
      fate: 'failed',
      words: PROVIDER_DECLINED,
      after: TURN_SENTENCE,
      failure: 'refused',
    })
    expect(endOf(ended({ kind: 'failed', sentence: TURN_SENTENCE, failure: 'turn' }), true)).toMatchObject({ words: TURN_SENTENCE, after: null })
  })
})

describe('the list', () => {
  it('keeps the open change, and changes one exchange without touching the list it was given', () => {
    const list = [exchange(1), exchange(2, { fate: 'open' })]
    expect(openOf(list)?.id).toBe(2)
    expect(keptOpen(list).map((each) => each.fate)).toEqual(['kept', 'kept'])
    expect(patched(list, 1, { fate: 'undone' })[0].fate).toBe('undone')
    expect(list.map((each) => each.fate)).toEqual(['kept', 'open'])
    expect(openOf(keptOpen(list))).toBeNull()
  })

  it('the card is the latest, unless it was kept, undone or dismissed; Earlier is the rest, newest first', () => {
    const working = [exchange(1), exchange(2, { fate: 'undone' }), exchange(3, { fate: 'working' })]
    expect(cardOf(working)?.id).toBe(3)
    expect(earlierOf(working).map((each) => each.id)).toEqual([2, 1])
    expect(cardOf([exchange(1)])).toBeNull()
    expect(cardOf([exchange(1, { fate: 'undone' })])).toBeNull()
    expect(cardOf([exchange(1, { fate: 'failed', dismissed: true })])).toBeNull()
    expect(earlierOf([exchange(1), exchange(2)]).map((each) => each.id)).toEqual([2, 1])
  })

  it('says each fate in Earlier’s words', () => {
    expect(fateWords(exchange(1, { touched: 2 }))).toBe(keptTiles(2))
    expect(fateWords(exchange(1, { fate: 'undone' }))).toBe(FATE_WORDS.undone)
    expect(fateWords(exchange(1, { fate: 'stopped' }))).toBe(FATE_WORDS.stopped)
    expect(fateWords(exchange(1, { fate: 'no_change' }))).toBe(FATE_WORDS.no_change)
    expect(fateWords(exchange(1, { fate: 'failed', failure: 'unreachable' }))).toBe(FATE_WORDS.unreachable)
    expect(fateWords(exchange(1, { fate: 'failed', failure: 'refused' }))).toBe(FATE_WORDS.refused)
    expect(fateWords(exchange(1, { fate: 'failed', failure: 'turn' }))).toBe(FATE_WORDS.failed)
  })

  it('names a tile by its label, a heading by its words, or a part by its id when it has none', () => {
    expect(tileLabelOf(WORKED_DOCUMENT, 'orders_count')).toBe('Orders since Monday')
    expect(tileLabelOf(WORKED_DOCUMENT, 'title')).toBe('Orders and tasks this week')
    expect(tileLabelOf(WORKED_DOCUMENT, 'figures')).toBe('figures')
    expect(tileLabelOf(null, 'orders_count')).toBe('orders_count')
  })
})
