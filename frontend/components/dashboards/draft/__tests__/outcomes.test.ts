/**
 * PRD-300 US-213, US-214 — the pure readings of the draft screens: what a save says, in the frame's words; which
 * parts a change marks "Changed, not saved"; the note a turn leaves; which starting points a workspace with nothing
 * connected is offered.
 */
import { describe, expect, it } from 'vitest'

import { WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { addHeading, setFeedEvery, setLabel } from '@/lib/dashboards/edit'
import { setWidth } from '@/lib/dashboards/width-edit'
import {
  NOTHING_ADDED,
  NO_DRAFT,
  NO_DRAFT_MADE,
  SAVED_MANAGERS_ONLY,
  SAVED_WAITING,
  SHOWN_NOW_OUTCOME,
  WAITING_BY_YOU,
  savedEveryone,
} from '@/lib/dashboards/labels'
import type { Starter } from '@/lib/dashboards/types'

import { changedIdsOf, madeSentence, noteOf, versionSentence } from '../outcomes'
import { startersToOffer } from '../starters'
import { DRAFT, savedChange } from './draft-fixtures'

describe('what a save says', () => {
  it('says who sees a new dashboard now, or that it waits for another manager', () => {
    expect(madeSentence(savedChange('workspace', false), 'Acme')).toBe(savedEveryone('Acme'))
    expect(madeSentence(savedChange('managers', false), 'Acme')).toBe(SAVED_MANAGERS_ONLY)
    expect(madeSentence(savedChange('workspace', true), 'Acme')).toBe(SAVED_WAITING)
  })

  it('says a version is shown at once, or waits', () => {
    expect(versionSentence(savedChange('workspace', false))).toBe(SHOWN_NOW_OUTCOME)
    expect(versionSentence(savedChange('workspace', true))).toBe(WAITING_BY_YOU)
  })
})

describe('the parts a change marks', () => {
  it('marks a part changed, a part added and the tiles whose source changed, never the dashboard itself', () => {
    const relabelled = setLabel(WORKED_DOCUMENT, 'tasks_chart', 'Tasks by state').message
    expect([...changedIdsOf(WORKED_DOCUMENT, relabelled)]).toEqual(['tasks_chart'])
    const added = addHeading(WORKED_DOCUMENT).message
    const marked = changedIdsOf(WORKED_DOCUMENT, added)
    expect(marked.has('root')).toBe(false)
    expect(marked.size).toBe(1)
    const slower = setFeedEvery(WORKED_DOCUMENT, 'orders', 7200).message
    expect([...changedIdsOf(WORKED_DOCUMENT, slower)].sort()).toEqual(['latest', 'orders_count'])
  })

  it('does not mark a part whose width is written as full where it had none', () => {
    const written = setWidth(WORKED_DOCUMENT, 'latest', 'half').message
    const back = { ...written, createSurface: { ...written.createSurface, components: written.createSurface.components.map((part) => (part.id === 'latest' ? { ...part, width: 'full' } : part)) } }
    expect(changedIdsOf(WORKED_DOCUMENT, back).size).toBe(0)
    expect([...changedIdsOf(WORKED_DOCUMENT, written)]).toEqual(['latest'])
  })

  it('marks nothing when nothing differs, or when no version is shown', () => {
    expect(changedIdsOf(WORKED_DOCUMENT, WORKED_DOCUMENT).size).toBe(0)
    expect(changedIdsOf(null, WORKED_DOCUMENT).size).toBe(0)
  })
})

describe('the note a turn leaves', () => {
  it('holds Auto’s closing words beside a draft, and nothing when it said none', () => {
    expect(noteOf({ outcome: { kind: 'drafted', draft: DRAFT }, chatId: 'c', words: 'I left out refunds.' }, false)).toEqual({ words: 'I left out refunds.' })
    expect(noteOf({ outcome: { kind: 'drafted', draft: DRAFT }, chatId: 'c', words: '' }, false)).toBeNull()
  })

  it('says no draft was made, or that nothing was added to the draft already there', () => {
    const none = { outcome: { kind: 'no_draft', sentence: NO_DRAFT } as const, chatId: 'c', words: '' }
    expect(noteOf(none, false)).toEqual({ words: NO_DRAFT, after: NO_DRAFT_MADE })
    expect(noteOf({ ...none, words: 'Nothing can show that.' }, true)).toEqual({ words: 'Nothing can show that.', after: NOTHING_ADDED })
  })
})

describe('the starting points offered', () => {
  const agents: Starter = { key: 'a', title: 'A', described_as: 'a', apps: [], ready: true, document: WORKED_DOCUMENT }
  const shop: Starter = { key: 's', title: 'S', described_as: 's', apps: [{ app: 'SHOP', label: 'Shop', connected: false }], ready: false, document: null }

  it('offers only the ones that need no app when nothing is connected', () => {
    expect(startersToOffer([agents, shop], true)).toEqual([agents])
    expect(startersToOffer([agents, shop], false)).toEqual([agents, shop])
  })
})
