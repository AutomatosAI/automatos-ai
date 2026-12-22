/**
 * PRD-293 §4.5 — a save clears only what it sent, as it was sent: an edit made while it was out stays.
 */
import { describe, expect, it } from 'vitest'

import { editsSinceSave } from '../edits-since-save'

describe('editsSinceSave', () => {
  it('clears each entry the save sent unchanged', () => {
    expect(editsSinceSave({ 11: '25', 12: '5' }, { 11: '25', 12: '5' })).toEqual({})
  })

  it('keeps an entry typed again during the save, and one first typed during it', () => {
    expect(editsSinceSave({ 11: '26', 12: '5', 13: '3' }, { 11: '25', 12: '5' })).toEqual({ 11: '26', 13: '3' })
  })

  it('returns a new object and leaves both arguments as they were', () => {
    const now = { name: 'Ada', email: 'a@example.test' }
    const sent = { name: 'Ada' }
    const kept = editsSinceSave(now, sent)
    expect(kept).toEqual({ email: 'a@example.test' })
    expect(now).toEqual({ name: 'Ada', email: 'a@example.test' })
    expect(sent).toEqual({ name: 'Ada' })
  })
})
