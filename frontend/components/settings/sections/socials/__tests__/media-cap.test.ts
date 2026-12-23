/**
 * PRD-315 — the monthly media cap's box: which amounts it takes, and when what it holds is a change to save.
 */
import { describe, expect, it } from 'vitest'

import { MAX_CAP_USD, capOf, mediaCapForm } from '../media-cap'

const CAPS = { monthly_usd: 30, per_post_usd: 10, problem: null }

describe('the amounts the box takes', () => {
  it.each([['0', 0], ['30', 30], [' 12.5 ', 12.5], ['4.05', 4.05], [String(MAX_CAP_USD), MAX_CAP_USD]])('%j is %d', (text, amount) => {
    expect(capOf(text)).toBe(amount)
  })

  it.each(['', ' ', '-1', '1e3', '4.555', '$30', '1,000', 'NaN', String(MAX_CAP_USD + 1)])('%j is not one', (text) => {
    expect(capOf(text)).toBeUndefined()
  })
})

describe('what there is to save', () => {
  it('is nothing until something is typed, nor when the same amount is typed another way', () => {
    expect(mediaCapForm(CAPS, null)).toEqual({ text: '30', amount: 30, dirty: false })
    expect(mediaCapForm(CAPS, '30.00')).toEqual({ text: '30.00', amount: 30, dirty: false })
  })

  it('is a changed amount, or a box that does not read as one', () => {
    expect(mediaCapForm(CAPS, '31')).toEqual({ text: '31', amount: 31, dirty: true })
    expect(mediaCapForm(CAPS, '')).toEqual({ text: '', amount: undefined, dirty: true })
  })

  it('is any amount, 0 included, over a saved value the server could not read, which shows as an empty box', () => {
    const unreadable = { ...CAPS, monthly_usd: 0, problem: 'not a number of dollars' }
    expect(mediaCapForm(unreadable, null)).toEqual({ text: '', amount: undefined, dirty: false })
    expect(mediaCapForm(unreadable, '0')).toEqual({ text: '0', amount: 0, dirty: true })
    expect(mediaCapForm(unreadable, '')).toEqual({ text: '', amount: undefined, dirty: false })
  })
})
