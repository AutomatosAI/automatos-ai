/** PRD-315 8.4 — the Marketplace's one pair of words, Add and Remove, and how it says how often a listing was added. */
import { describe, expect, it } from 'vitest'

import { registrationWord } from '../package-types'
import { addNamed, addedTimes, addedToast, alreadyAddedToast, removeNamed, removedToast } from '../words'

describe('how often a listing was added', () => {
  it.each([
    [undefined, 'Not added yet'],
    [0, 'Not added yet'],
    [1, 'Added once'],
    [42, 'Added 42 times'],
    [1500, 'Added 1.5k times'],
    [2000000, 'Added 2.0M times'],
  ])('%s: %s', (count, words) => {
    expect(addedTimes(count)).toBe(words)
  })
})

describe('the buttons and toasts', () => {
  it('name the thing', () => {
    expect(addNamed('PDF')).toBe('Add PDF')
    expect(removeNamed('PDF')).toBe('Remove PDF')
    expect(addedToast('Skill', 'PDF')).toEqual({ title: 'Skill added', description: 'PDF is now in your workspace.' })
    expect(alreadyAddedToast('PDF')).toEqual({ title: 'Already added', description: 'PDF is already in your workspace.' })
    expect(removedToast('Skill', 'PDF')).toEqual({ title: 'Skill removed', description: 'PDF is no longer in your workspace.' })
  })
})

describe('what became of each member of a package', () => {
  it.each([
    ['installed', 'Added'],
    ['cloned', 'Added'],
    ['already_installed', 'Already added'],
    ['failed', 'Not added'],
    ['needs_key', 'Needs a key'],
    ['provider_locked', 'provider locked'],
  ])('%s reads %s', (status, words) => {
    expect(registrationWord(status)).toBe(words)
  })
})
