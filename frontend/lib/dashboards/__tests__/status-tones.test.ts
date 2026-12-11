/**
 * PRD-300 US-230 (D22, decided by the owner, 11 Dec 2026) — a `List`'s status colours in the browser: how an item's
 * status finds its tone (text only, the whole word, trimmed and in any case), and the `List` schema taking and
 * refusing the shapes the server takes and refuses (orchestrator/tests/test_prd300_w2b_components.py).
 */
import { describe, expect, it } from 'vitest'

import { ListApi } from '@/lib/a2ui/apis'

import { foldedWord, toneOfStatus, tonesOf, wordsAreDistinct } from '../status-tones'

const TONES = [
  { status: 'Overdue', tone: 'bad' },
  { status: 'paid', tone: 'good' },
  { status: 'Waiting a week', tone: 'warn' },
] as const

const LIST = { label: 'Orders', items: [{ title: 'One', status: 'Paid' }] }

function takes(tones: unknown): boolean {
  return ListApi.schema.safeParse({ ...LIST, tones }).success
}

describe('a status word’s tone', () => {
  it('folds a word by trimming it and lowering its case', () => {
    expect(foldedWord('  Paid IN Full ')).toBe('paid in full')
  })

  it('matches the whole word, trimmed and in any case', () => {
    expect(toneOfStatus('Overdue', TONES)).toBe('bad')
    expect(toneOfStatus('  PAID ', TONES)).toBe('good')
    expect(toneOfStatus('waiting a WEEK', TONES)).toBe('warn')
  })

  it('gives no tone to a word with no entry, a part of a word, a number or true or false', () => {
    expect(toneOfStatus('Paid late', TONES)).toBeNull()
    expect(toneOfStatus('Overdue?', TONES)).toBeNull()
    expect(toneOfStatus('Wait', TONES)).toBeNull()
    expect(toneOfStatus('', TONES)).toBeNull()
    expect(toneOfStatus(7, [{ status: '7', tone: 'bad' }])).toBeNull()
    expect(toneOfStatus(true, [{ status: 'true', tone: 'good' }])).toBeNull()
    expect(toneOfStatus(undefined, TONES)).toBeNull()
  })

  it('reads only the entries of a list, and none when the page holds none', () => {
    expect(tonesOf(TONES)).toEqual(TONES)
    expect(tonesOf(undefined)).toEqual([])
    expect(tonesOf({ '@path': '/feeds/orders/data/rows' })).toEqual([])
  })

  it('tells words that differ only in case or spaces apart from words that differ', () => {
    expect(wordsAreDistinct([{ status: 'Paid' }, { status: 'Paid in full' }])).toBe(true)
    expect(wordsAreDistinct([{ status: 'Paid' }, { status: ' PAID ' }])).toBe(false)
  })
})

describe('the List schema’s tones', () => {
  it('takes no tones, an empty list, and up to twelve entries of the three tones', () => {
    expect(ListApi.schema.safeParse(LIST).success).toBe(true)
    expect(takes([])).toBe(true)
    expect(takes(TONES)).toBe(true)
    expect(takes(Array.from({ length: 12 }, (_, index) => ({ status: `Word ${index}`, tone: 'good' })))).toBe(true)
  })

  it.each([
    ['thirteen entries', Array.from({ length: 13 }, (_, index) => ({ status: `Word ${index}`, tone: 'good' }))],
    ['an empty word', [{ status: '', tone: 'good' }]],
    ['a word of spaces', [{ status: '   ', tone: 'good' }]],
    ['a word over sixty characters', [{ status: 'w'.repeat(61), tone: 'good' }]],
    ['a tone not of the three', [{ status: 'Late', tone: 'warning' }]],
    ['an entry with no tone', [{ status: 'Late' }]],
    ['an entry with another key', [{ status: 'Late', tone: 'bad', colour: 'red' }]],
    ['a binding as the list', { '@path': '/feeds/orders/data/rows' }],
    ['a binding as a word', [{ status: { '@path': '/feeds/orders/data/total' }, tone: 'bad' }]],
    ['a binding as a tone', [{ status: 'Late', tone: { '@path': '/feeds/orders/data/total' } }]],
    ['the same word twice in another case', [{ status: 'Paid', tone: 'good' }, { status: ' PAID ', tone: 'bad' }]],
  ])('refuses %s', (_case, tones) => {
    expect(takes(tones)).toBe(false)
  })

  it('still refuses an item with a tone of its own', () => {
    expect(ListApi.schema.safeParse({ ...LIST, items: [{ title: 'One', tone: 'bad' }] }).success).toBe(false)
  })
})
