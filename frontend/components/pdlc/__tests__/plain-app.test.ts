/** Sentences a day is put into: one sentence each, with the day where someone would say it. */
import { describe, expect, it } from 'vitest'

import { finishedSentence, moreNeeded } from '../front/plain-app'

describe('what finished', () => {
  const yesterday = new Date(Date.now() - 24 * 60 * 60 * 1000).toISOString()

  it.each([
    ['“Faster search” was sent back to Sam.', '“Faster search” was sent back to Sam yesterday.'],
    ['“Faster search” was released in Customer Portal, approved by Priya and Sam.', '“Faster search” was released in Customer Portal yesterday, approved by Priya and Sam.'],
    ['“Text, approved by all” was merged in Shop.', '“Text, approved by all” was merged in Shop yesterday.'],
    ['“Faster search” was released in Shop, and then taken back.', '“Faster search” was released in Shop, and then taken back yesterday.'],
    ['Priya said no to “v1.2”', 'Priya said no to “v1.2” yesterday.'],
  ])('%s', (text, sentence) => {
    expect(finishedSentence({ text, at: yesterday, href: '' })).toBe(sentence)
  })

  it('stays as it is without a day', () => {
    expect(finishedSentence({ text: 'It was merged.', at: null, href: '' })).toBe('It was merged.')
  })
})

it.each([[1, 'One more is needed.'], [2, 'Two more are needed.'], [7, '7 more are needed.']])('%i more', (count, words) => {
  expect(moreNeeded(count)).toBe(words)
})
