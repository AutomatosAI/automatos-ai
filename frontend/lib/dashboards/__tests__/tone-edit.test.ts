/**
 * PRD-300 US-230 (D22, decided by the owner, 11 Dec 2026) — a list's status colours changed by hand, each edit pure:
 * a word added with its tone (kept trimmed), a word or a tone changed, a word removed (the last takes `tones` with
 * it). Each refuses with its sentence where the server would refuse: a word that shows nothing, a word already
 * listed in any case or with spaces around it, a thirteenth word, a part that is not a list. None touches the
 * message given.
 */
import { describe, expect, it } from 'vitest'

import { componentOf } from '../document'
import {
  NOT_A_LIST_TONES,
  NO_SUCH_TONE,
  STATUS_WORD_LENGTH,
  TONES_FULL,
  statusWordListed,
} from '../labels'
import { addStatusTone, removeStatusTone, setStatusTone, setStatusWord } from '../tone-edit'
import type { PageMessage } from '../types'
import { GROUPED_COMPONENTS, GROUPED_DOCUMENT, groupedWith } from './section-fixtures'

const LIST = 'latest_list'
const FROZEN_COPY = JSON.stringify(GROUPED_DOCUMENT)

function tonesIn(message: PageMessage): unknown {
  return componentOf(message, LIST)?.tones
}

/** The grouped dashboard with the list's tones given. */
function withTones(tones: readonly { status: string; tone: string }[]): PageMessage {
  return groupedWith(GROUPED_COMPONENTS.map((component) => (component.id === LIST ? { ...component, tones } : component)))
}

const TWO = withTones([{ status: 'Overdue', tone: 'bad' }, { status: 'Paid', tone: 'good' }])

describe('a list’s status colours', () => {
  it('adds a word with its tone, trimmed, at the end', () => {
    const first = addStatusTone(GROUPED_DOCUMENT, LIST, '  Overdue ', 'bad')
    expect(first.refused).toBeNull()
    expect(tonesIn(first.message)).toEqual([{ status: 'Overdue', tone: 'bad' }])
    const second = addStatusTone(first.message, LIST, 'Waiting', 'warn')
    expect(tonesIn(second.message)).toEqual([{ status: 'Overdue', tone: 'bad' }, { status: 'Waiting', tone: 'warn' }])
    expect(JSON.stringify(GROUPED_DOCUMENT)).toBe(FROZEN_COPY)
  })

  it('changes a word and a tone, and keeps the others', () => {
    const word = setStatusWord(TWO, LIST, 1, 'Paid in full')
    expect(word.refused).toBeNull()
    expect(tonesIn(word.message)).toEqual([{ status: 'Overdue', tone: 'bad' }, { status: 'Paid in full', tone: 'good' }])
    const tone = setStatusTone(TWO, LIST, 0, 'warn')
    expect(tonesIn(tone.message)).toEqual([{ status: 'Overdue', tone: 'warn' }, { status: 'Paid', tone: 'good' }])
    expect(setStatusWord(TWO, LIST, 0, ' OVERDUE ').refused).toBeNull()
  })

  it('removes a word, and the last one takes the status colours with it', () => {
    const one = removeStatusTone(TWO, LIST, 0)
    expect(tonesIn(one.message)).toEqual([{ status: 'Paid', tone: 'good' }])
    const none = removeStatusTone(one.message, LIST, 0)
    expect(none.refused).toBeNull()
    expect(componentOf(none.message, LIST)).not.toHaveProperty('tones')
    expect(componentOf(none.message, LIST)).toEqual(componentOf(GROUPED_DOCUMENT, LIST))
  })

  it('refuses a word that shows nothing or is longer than sixty characters', () => {
    for (const word of ['', '   ', 'w'.repeat(61)]) {
      const refused = addStatusTone(TWO, LIST, word, 'good')
      expect(refused.refused).toBe(STATUS_WORD_LENGTH)
      expect(refused.message).toBe(TWO)
    }
    expect(setStatusWord(TWO, LIST, 0, '  ').refused).toBe(STATUS_WORD_LENGTH)
  })

  it('refuses a word already listed, in any case or with spaces around it', () => {
    expect(addStatusTone(TWO, LIST, ' paid ', 'bad').refused).toBe(statusWordListed('paid'))
    expect(setStatusWord(TWO, LIST, 0, 'PAID').refused).toBe(statusWordListed('PAID'))
  })

  it('refuses a thirteenth word', () => {
    const twelve = withTones(Array.from({ length: 12 }, (_, index) => ({ status: `Word ${index}`, tone: 'good' })))
    const refused = addStatusTone(twelve, LIST, 'One more', 'bad')
    expect(refused.refused).toBe(TONES_FULL)
    expect(refused.message).toBe(twelve)
  })

  it('refuses a part that is not a list, and a row it does not have', () => {
    expect(addStatusTone(GROUPED_DOCUMENT, 'orders_count', 'Paid', 'good').refused).toBe(NOT_A_LIST_TONES)
    expect(setStatusTone(TWO, LIST, 2, 'bad').refused).toBe(NO_SUCH_TONE)
    expect(removeStatusTone(TWO, LIST, -1).refused).toBe(NO_SUCH_TONE)
  })
})
