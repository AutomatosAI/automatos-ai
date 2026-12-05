/**
 * PRD-291 US-105, shared by PRD-293 US-401 — which moves ask Save, Discard or Stay first, and which clicks are
 * moves at all. The page gives its own "same page" rule; here a Settings-like one (the same section, under any
 * sub-path). The agent page's own rule is tested with the agent page (`agents/page/__tests__/agent-leave.test.ts`).
 */
import { describe, expect, it } from 'vitest'

import { asksBeforeLeaving, opensInPlace } from '../leave-decision'
import type { PageKeyRule, SamePageRule } from '../leave-decision'

const ORIGIN = 'https://app.example.test'
const from = '/settings/auto'

/** The section is the first segment under /settings: /settings/auto and /settings/auto/advanced are one. */
const sameSection: SamePageRule = (fromPath, toPath) => {
  const section = (path: string) => (path.startsWith('/settings/') ? path.split('/')[2] : null)
  return section(fromPath) !== null && section(fromPath) === section(toPath)
}

function asks(toHref: string, dirty = true, samePage: SamePageRule = sameSection): boolean {
  return asksBeforeLeaving({ dirty, fromPath: from, toHref, origin: ORIGIN, samePage })
}

describe('asksBeforeLeaving with a page rule of its own', () => {
  it('never asks with nothing unsaved', () => {
    expect(asks('/settings/channels', false)).toBe(false)
  })

  it('asks for another section and for another page', () => {
    expect(asks('/settings/channels')).toBe(true)
    expect(asks('/settings')).toBe(true)
    expect(asks('/chat')).toBe(true)
  })

  it('does not ask for a move the rule calls the same page, by path or by full URL', () => {
    expect(asks('/settings/auto/advanced')).toBe(false)
    expect(asks(`${ORIGIN}/settings/auto/advanced`)).toBe(false)
  })

  it('does not ask for this page itself (a hash, a query), whatever the rule', () => {
    const never: SamePageRule = () => false
    expect(asks('#temperature', true, never)).toBe(false)
    expect(asks('?x=1', true, never)).toBe(false)
  })

  it('asks for every other path when the rule accepts none', () => {
    expect(asks('/settings/auto/advanced', true, () => false)).toBe(true)
  })

  it('leaves another site to the browser’s own prompt', () => {
    expect(asks('https://docs.example.org/settings/auto')).toBe(false)
  })
})

describe('asksBeforeLeaving with a page key (an item opened in place by the query)', () => {
  const openItem: PageKeyRule = (address) => address.searchParams.get('item') ?? ''
  const fromItem = (toHref: string, fromHref = '/settings/prompts?item=a') => asksBeforeLeaving({
    dirty: true, fromPath: '/settings/prompts', fromHref, toHref, origin: ORIGIN, samePage: sameSection, pageKey: openItem,
  })

  it('asks for a move on the same path that closes the item or opens another', () => {
    expect(fromItem('/settings/prompts')).toBe(true)
    expect(fromItem('/settings/prompts?item=b')).toBe(true)
    expect(fromItem(`${ORIGIN}/settings/prompts`)).toBe(true)
  })

  it('does not ask for a move that keeps the item open (another parameter, a hash)', () => {
    expect(fromItem('/settings/prompts?item=a&run=7')).toBe(false)
    expect(fromItem('/settings/prompts?item=a#versions')).toBe(false)
  })

  it('opening an item from the list asks only when something is unsaved there', () => {
    expect(fromItem('/settings/prompts?item=a', '/settings/prompts')).toBe(true)
    expect(asksBeforeLeaving({
      dirty: false, fromPath: '/settings/prompts', toHref: '/settings/prompts', origin: ORIGIN, samePage: sameSection,
      fromHref: '/settings/prompts?item=a', pageKey: openItem,
    })).toBe(false)
  })

  it('still asks for another path by the page rule, and never asks on the same path without a key', () => {
    expect(fromItem('/settings/channels')).toBe(true)
    expect(asks('/settings/auto?item=b')).toBe(false)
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
