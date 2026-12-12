/**
 * PRD-301 §4.8, D13 (US-304) — a person's saved looks as pure functions: the name rule (1 to 40 characters of plain
 * text), the id rule "slug and suffix" (A-Z a-z 0-9 _ -, at most 64), the cap of 100, and the list with a look added,
 * renamed or removed, each a new list.
 */
import { describe, expect, it } from 'vitest'

import type { SavedStudioLook } from '../contract'
import {
  MAX_SAVED_LOOKS,
  SAVED_ID_MAX,
  SAVED_ID_RULE,
  SLUG_MAX,
  SUFFIX_LENGTH,
  isFull,
  renamedSavedLook,
  savedLookId,
  savedLookName,
  withSavedLook,
  withoutSavedLook,
} from '../saved-looks'
import { PLAIN_LOOK, STUDIO_LOOK } from './look-fixture'

const ID_PATTERN = /^[A-Za-z0-9_-]{1,64}$/

/** A stand-in for Math.random that answers the given numbers in turn, then the last one forever. */
function randomOf(...answers: number[]): () => number {
  let next = 0
  return () => answers[Math.min(next++, answers.length - 1)]
}

function savedLook(id: string, name: string): SavedStudioLook {
  return { id, name, look: STUDIO_LOOK }
}

describe('savedLookName', () => {
  it('tidies spaces and keeps a name of 1 to 40 characters', () => {
    expect(savedLookName('  Calm   blue ')).toBe('Calm blue')
    expect(savedLookName('x'.repeat(40))).toBe('x'.repeat(40))
  })

  it('refuses an empty name, one over 40 characters and one with control characters', () => {
    expect(savedLookName('   ')).toBeNull()
    expect(savedLookName('x'.repeat(41))).toBeNull()
    expect(savedLookName('Calm\u0007blue')).toBeNull()
  })
})

describe(`savedLookId (${SAVED_ID_RULE})`, () => {
  it('is the name as a slug, a dash and a random suffix', () => {
    expect(savedLookId('Calm blue, at night!', randomOf(0))).toBe(`calm-blue-at-night-${'a'.repeat(SUFFIX_LENGTH)}`)
  })

  it('falls back to "look" when nothing of the name is left, and always fits the contract', () => {
    expect(savedLookId('★ ☾', randomOf(0.99))).toBe(`look-${'9'.repeat(SUFFIX_LENGTH)}`)
    const long = savedLookId('a'.repeat(40) + ' ' + 'b'.repeat(40))
    expect(long.length).toBeLessThanOrEqual(SAVED_ID_MAX)
    expect(long).toMatch(ID_PATTERN)
    expect(long.length).toBeLessThanOrEqual(SLUG_MAX + 1 + SUFFIX_LENGTH)
  })
})

describe('the saved list', () => {
  it('adds the full look under the name with a new id, leaving the old list as it was', () => {
    const before = [savedLook('warm-aaaaaa', 'Warm')]
    const after = withSavedLook(before, 'Calm blue', PLAIN_LOOK, randomOf(0.5))
    expect(after).toHaveLength(2)
    expect(after[1]).toEqual({ id: expect.stringMatching(/^calm-blue-[a-z0-9]{6}$/), name: 'Calm blue', look: PLAIN_LOOK })
    expect(before).toHaveLength(1)
  })

  it('never gives a new look an id the list already has', () => {
    const before = [savedLook('warm-aaaaaa', 'Warm')]
    const after = withSavedLook(before, 'Warm', PLAIN_LOOK, randomOf(0, 0, 0, 0, 0, 0, 0.5))
    expect(after[1].id).not.toBe('warm-aaaaaa')
    expect(after[1].id).toMatch(/^warm-[a-z0-9]{6}$/)
  })

  it('renames one look and removes one, by id', () => {
    const before = [savedLook('warm-aaaaaa', 'Warm'), savedLook('cool-bbbbbb', 'Cool')]
    expect(renamedSavedLook(before, 'cool-bbbbbb', 'Cold')).toEqual([before[0], { ...before[1], name: 'Cold' }])
    expect(withoutSavedLook(before, 'warm-aaaaaa')).toEqual([before[1]])
    expect(before.map((each) => each.name)).toEqual(['Warm', 'Cool'])
  })

  it(`is full at ${MAX_SAVED_LOOKS} looks`, () => {
    const many = Array.from({ length: MAX_SAVED_LOOKS }, (_, index) => savedLook(`look-${index}`, `Look ${index}`))
    expect(isFull(many.slice(1))).toBe(false)
    expect(isFull(many)).toBe(true)
  })
})
