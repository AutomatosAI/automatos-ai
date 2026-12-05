/** PRD-291 US-105 — which moves ask Save, Discard or Stay first, and which clicks are moves at all. */
import { describe, expect, it } from 'vitest'

import { asksBeforeLeaving, opensInPlace } from '../leave-decision'

const ORIGIN = 'https://app.example.test'
const from = '/agents/12/model'

function asks(toHref: string, dirty = true, fromPath = from): boolean {
  return asksBeforeLeaving({ dirty, fromPath, toHref, origin: ORIGIN })
}

describe('asksBeforeLeaving', () => {
  it('never asks with nothing unsaved', () => {
    expect(asks('/chat', false)).toBe(false)
  })

  it('asks for another agent in the list', () => {
    expect(asks('/agents/13')).toBe(true)
  })

  it('asks for a menu entry, the Roster and the New agent form', () => {
    expect(asks('/documents')).toBe(true)
    expect(asks('/agents')).toBe(true)
    expect(asks('/agents/new')).toBe(true)
  })

  it('asks for Org Chart and Skills, which are pages of their own and never an agent (PRD-291 §4.10)', () => {
    expect(asks('/agents/org-chart')).toBe(true)
    expect(asks('/agents/skills')).toBe(true)
    expect(asks(`${ORIGIN}/agents/skills`)).toBe(true)
    expect(asks('/agents/skills', true, '/agents/new')).toBe(true)
  })

  it("does not ask between this agent's tabs, by path or by full URL", () => {
    expect(asks('/agents/12')).toBe(false)
    expect(asks('/agents/12/heartbeat')).toBe(false)
    expect(asks(`${ORIGIN}/agents/12/persona`)).toBe(false)
  })

  it('does not ask for this page itself (a hash, a query)', () => {
    expect(asks('#tools')).toBe(false)
    expect(asks('?x=1')).toBe(false)
  })

  it('leaves another site to the browser’s own prompt', () => {
    expect(asks('https://docs.example.org/agents')).toBe(false)
  })

  it('asks for any other page from the New agent form', () => {
    expect(asks('/agents/12', true, '/agents/new')).toBe(true)
    expect(asks('/agents/new', true, '/agents/new')).toBe(false)
  })
})

const plain = { button: 0, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false, target: '', download: false }

describe('opensInPlace', () => {
  it('is a plain left click on a link that opens here', () => {
    expect(opensInPlace(plain)).toBe(true)
    expect(opensInPlace({ ...plain, target: '_self' })).toBe(true)
  })

  it('is not a click that opens a new tab or window, or a download', () => {
    expect(opensInPlace({ ...plain, metaKey: true })).toBe(false)
    expect(opensInPlace({ ...plain, ctrlKey: true })).toBe(false)
    expect(opensInPlace({ ...plain, shiftKey: true })).toBe(false)
    expect(opensInPlace({ ...plain, altKey: true })).toBe(false)
    expect(opensInPlace({ ...plain, button: 1 })).toBe(false)
    expect(opensInPlace({ ...plain, target: '_blank' })).toBe(false)
    expect(opensInPlace({ ...plain, download: true })).toBe(false)
  })
})
