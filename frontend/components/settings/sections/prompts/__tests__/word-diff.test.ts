/**
 * PRD-294 §4.5 — the word diff a test result marks: the live side keeps what only it says, the draft side what
 * only it says, and both keep what they share.
 */
import { describe, expect, it } from 'vitest'

import { MAX_DIFF_WORDS, sideOf, wordDiff } from '../word-diff'

function text(parts: readonly { text: string }[]): string {
  return parts.map((part) => part.text).join('')
}

describe('wordDiff', () => {
  it('rebuilds each answer from its side, marking only what differs', () => {
    const live = 'I will refund it now.'
    const draft = 'A refund needs approval now.'
    const parts = wordDiff(live, draft)
    expect(text(sideOf(parts, 'live'))).toBe(live)
    expect(text(sideOf(parts, 'draft'))).toBe(draft)
    expect(text(parts.filter((part) => part.kind === 'removed'))).toContain('will')
    expect(text(parts.filter((part) => part.kind === 'added'))).toContain('approval')
    expect(text(parts.filter((part) => part.kind === 'same'))).toContain('refund')
  })

  it('keeps a shared word as shared when the answers share more spaces than words', () => {
    const parts = wordDiff('alpha beta gamma delta', 'gamma one two three')
    expect(text(parts.filter((part) => part.kind === 'same'))).toContain('gamma')
    expect(text(parts.filter((part) => part.kind === 'removed'))).toBe('alpha beta delta')
    expect(text(parts.filter((part) => part.kind === 'added'))).toBe('one two three')
  })

  it('rebuilds each side space for space, at the start and the end too', () => {
    const live = '  Refund it  today. '
    const draft = 'Refund  it today.\n'
    const parts = wordDiff(live, draft)
    expect(text(sideOf(parts, 'live'))).toBe(live)
    expect(text(sideOf(parts, 'draft'))).toBe(draft)
  })

  it('marks nothing when the answers are the same', () => {
    expect(wordDiff('Same answer.', 'Same answer.')).toEqual([{ kind: 'same', text: 'Same answer.' }])
  })

  it('shows two long answers whole, each as its own', () => {
    const long = 'word '.repeat(MAX_DIFF_WORDS)
    expect(wordDiff(long, 'short')).toEqual([{ kind: 'removed', text: long }, { kind: 'added', text: 'short' }])
  })
})
