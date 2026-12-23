/**
 * PRD-292 §4.4 (US-106) — the counts beside Command Centre's sub-entries, as data (counts.ts) and
 * words (copy.ts): only Summary, Questions and Watchlist carry one; zero, loading and failed carry
 * none; the map is frozen; the questions list is read for every workspace role, never without one.
 */
import { describe, expect, it } from 'vitest'

import { subEntryCountNote, subEntryLinkName } from '../copy'
import {
  countFor,
  countOf,
  mayReadQuestions,
  NO_COUNTS,
  QUESTIONS_COUNT_ID,
  subEntryCounts,
  SUMMARY_COUNT_ID,
  WATCHLIST_COUNT_ID,
} from '../counts'

const total = (data: { total: number }) => data.total

describe('PRD-292 §4.4 — the counts map', () => {
  it('maps Summary to Needs you, Questions to the open questions and Watchlist to the live watches', () => {
    expect(subEntryCounts({ needsYou: 16, questions: 3, watches: 2 })).toEqual({
      [SUMMARY_COUNT_ID]: 16,
      [QUESTIONS_COUNT_ID]: 3,
      [WATCHLIST_COUNT_ID]: 2,
    })
  })

  it('leaves a zero out, and is frozen', () => {
    const counts = subEntryCounts({ needsYou: 0, questions: 4, watches: 0 })
    expect(counts).toEqual({ [QUESTIONS_COUNT_ID]: 4 })
    expect(Object.isFrozen(counts)).toBe(true)
    expect(Object.isFrozen(NO_COUNTS)).toBe(true)
  })

  it('gives 0 for a sub-entry it does not name, Board included', () => {
    const counts = subEntryCounts({ needsYou: 16, questions: 3, watches: 2 })
    expect(countFor(counts, 'cmd/board')).toBe(0)
    expect(countFor(counts, 'cmd/calendar')).toBe(0)
    expect(countFor(counts, 'toString')).toBe(0)
    expect(countFor(counts, SUMMARY_COUNT_ID)).toBe(16)
  })
})

describe('PRD-292 §4.4 — a read becomes a count', () => {
  it('reads the number from loaded data', () => {
    expect(countOf({ data: { total: 7 }, isError: false }, total)).toBe(7)
  })

  it('is 0 while loading, after a failure (even with older data), and with no read at all', () => {
    expect(countOf<{ total: number }>({ data: undefined, isError: false }, total)).toBe(0)
    expect(countOf({ data: { total: 7 }, isError: true }, total)).toBe(0)
    expect(countOf<{ total: number }>(undefined, total)).toBe(0)
  })
})

describe('PRD-292 §4.4 — who the questions list is read for', () => {
  // PRD-292 (owner's decision, 4 Dec 2026): every workspace role reads the questions; a member answers
  // them too, a viewer only reads them.
  it.each(['owner', 'admin', 'editor', 'member', 'viewer'])('a workspace %s: yes', (role) => {
    expect(mayReadQuestions(role)).toBe(true)
  })

  it.each([[null], [undefined], [''], ['guest']])('%s (no workspace role): no', (role) => {
    expect(mayReadQuestions(role)).toBe(false)
  })
})

describe('PRD-292 §4.4 — the count in words', () => {
  it.each([
    [SUMMARY_COUNT_ID, 16, '16 waiting'],
    [QUESTIONS_COUNT_ID, 3, '3 open'],
    [WATCHLIST_COUNT_ID, 2, '2 live'],
    ['x/y', 5, '5'],
  ])('%s with %d says "%s"', (childId, count, words) => {
    expect(subEntryCountNote(childId, count)).toBe(words)
  })

  it("names a counted link by its label and the count in words, and leaves an uncounted one to its label", () => {
    expect(subEntryLinkName('Summary', SUMMARY_COUNT_ID, 16)).toBe('Summary, 16 waiting')
    expect(subEntryLinkName('Board', 'cmd/board', 0)).toBeUndefined()
  })
})
