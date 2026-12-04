/**
 * PRD-291 §4.10 (US-201) — an entry's sub-entries (`children`) in the browser's menu.
 *
 * - The parser carries `children` through, each sub-entry held to an entry's own rules; one bad
 *   sub-entry refuses the whole document; an empty list is read as none; an unknown field of a
 *   sub-entry is dropped, as an entry's is; a document without the field still parses.
 * - Within the active entry, the sub-entry whose `match` is the longest prefix is the active one
 *   (`resolveActiveChildId`, `activeMenuIds`); the top-level answer is unchanged by sub-entries.
 * - The copy kept on the device round-trips a menu with sub-entries and still reads an old one.
 */
import { afterEach, describe, expect, it } from 'vitest'

import { activeMenuIds, resolveActiveChildId, resolveActiveEntryId } from '../active'
import { keepMenu, keptMenuKey, readKeptMenu } from '../keep'
import { parseMenuDocument } from '../parse'
import type { MenuDocument, MenuEntry } from '../types'
import { AGENTS_CHILDREN, CORE_MENU, KB_CHILDREN, WORKFORCE } from './menu-fixture'

const wire = (value: unknown): unknown => JSON.parse(JSON.stringify(value))

function entryOf(menu: MenuDocument | null, id: string): MenuEntry | undefined {
  return menu?.sections.flatMap((section) => section.entries).find((entry) => entry.id === id)
}

/** `menu` as it was served before sub-entries: no entry carries the key. */
function withoutChildren(menu: MenuDocument): MenuDocument {
  const strip = ({ children: _children, ...entry }: MenuEntry): MenuEntry => entry
  return {
    ...menu,
    sections: menu.sections.map((section) => ({ ...section, entries: section.entries.map(strip) })),
    footer: menu.footer.map(strip),
  }
}

/** Core's menu with Agent Management's `children` replaced by `children` (as served, unparsed). */
function withAgentsChildren(children: unknown): unknown {
  const served = wire(CORE_MENU) as { sections: { id: string; entries: { id: string }[] }[] }
  return {
    ...served,
    sections: served.sections.map((section) => ({
      ...section,
      entries: section.entries.map((entry) => (entry.id === 'agents' ? { ...entry, children } : entry)),
    })),
  }
}

const ROSTER = AGENTS_CHILDREN[0]

afterEach(() => {
  window.localStorage.clear()
})

describe('PRD-291 §4.10 — reading sub-entries', () => {
  it("carries the two entries' sub-entries through, in order, frozen", () => {
    const menu = parseMenuDocument(wire(CORE_MENU))
    expect(menu).toEqual(CORE_MENU)
    expect(entryOf(menu, 'agents')?.children).toEqual(AGENTS_CHILDREN)
    expect(entryOf(menu, 'kb')?.children).toEqual(KB_CHILDREN)
    expect(Object.isFrozen(entryOf(menu, 'agents')?.children)).toBe(true)
    expect(Object.isFrozen(entryOf(menu, 'agents')?.children?.[0])).toBe(true)
  })

  it('gives no other entry the key', () => {
    const menu = parseMenuDocument(wire(CORE_MENU))
    const carriers = [...(menu?.sections ?? []).flatMap((s) => s.entries), ...(menu?.footer ?? [])]
      .filter((entry) => 'children' in entry)
      .map((entry) => entry.id)
    // PRD-292 §4.3: Command Centre carries its seven sections too.
    expect(carriers).toEqual(['cmd', 'agents', 'kb'])
  })

  it('reads an empty list as no sub-entries', () => {
    expect(entryOf(parseMenuDocument(withAgentsChildren([])), 'agents')).not.toHaveProperty('children')
  })

  it('reads a document without the field, as served before sub-entries', () => {
    const old = withoutChildren(CORE_MENU)
    expect(parseMenuDocument(wire(old))).toEqual(old)
    expect(entryOf(parseMenuDocument(wire(old)), 'agents')).not.toHaveProperty('children')
  })

  it('keeps only the fields a sub-entry defines', () => {
    const menu = parseMenuDocument(withAgentsChildren([{ ...ROSTER, extra: 'ignored' }]))
    expect(entryOf(menu, 'agents')?.children?.[0]).toEqual(ROSTER)
    expect(entryOf(menu, 'agents')?.children?.[0]).not.toHaveProperty('extra')
  })

  it.each([
    ['a list that is not a list', 'roster'],
    ['null', null],
    ['a sub-entry that is not an object', ['roster']],
    ['an empty id', [{ ...ROSTER, id: '' }]],
    ['a numeric id', [{ ...ROSTER, id: 7 }]],
    ['a missing label', [{ ...ROSTER, label: undefined }]],
    ['a missing href', [{ ...ROSTER, href: undefined }]],
    ['a javascript: link', [{ ...ROSTER, href: 'javascript:alert(1)' }]],
    ['a protocol-relative link', [{ ...ROSTER, href: '//evil.example' }]],
    ['an https link', [{ ...ROSTER, href: 'https://docs.automatos.app' }]],
    ['a match that is not a list', [{ ...ROSTER, match: '/agents' }]],
    ['a match prefix outside the app', [{ ...ROSTER, match: ['agents'] }]],
    ['one bad sub-entry among good ones', [ROSTER, { ...AGENTS_CHILDREN[1], href: 'org-chart' }]],
  ])('refuses the whole document for sub-entries with %s', (_label, children) => {
    expect(parseMenuDocument(withAgentsChildren(children))).toBeNull()
  })
})

describe('PRD-291 §4.10 — the active sub-entry', () => {
  it.each([
    ['/agents', 'agents', 'agents/roster'],
    ['/agents/new', 'agents', 'agents/roster'],
    ['/agents/12', 'agents', 'agents/roster'],
    ['/agents/12/model', 'agents', 'agents/roster'],
    ['/agents/org-chart', 'agents', 'agents/org-chart'],
    ['/agents/skills', 'agents', 'agents/skills'],
    ['/agents/skillset', 'agents', 'agents/roster'],
    ['/documents', 'kb', 'kb/documents'],
    ['/documents/database', 'kb', 'kb/database'],
    ['/documents/codegraph', 'kb', 'kb/codegraph'],
    ['/documents/knowledge-graph', 'kb', 'kb/knowledge-graph'],
    ['/documents/memory', 'kb', 'kb/memory'],
  ])('%s is %s, and within it %s', (pathname, entryId, childId) => {
    expect(resolveActiveChildId(CORE_MENU, pathname)).toBe(childId)
    expect(activeMenuIds(CORE_MENU, pathname)).toEqual({ entryId, childId })
  })

  it.each([
    ['/tools', 'tools'],
    ['/chat/123', 'chat'],
    ['/settings/profile', 'settings'],
    ['/nowhere', null],
  ])('%s has no active sub-entry: its entry has none, or there is no entry', (pathname, entryId) => {
    expect(resolveActiveChildId(CORE_MENU, pathname)).toBeNull()
    expect(activeMenuIds(CORE_MENU, pathname)).toEqual({ entryId, childId: null })
  })

  it("has no active sub-entry when none of the entry's sub-entries matches", () => {
    const agents = { ...WORKFORCE.entries[0], children: AGENTS_CHILDREN.slice(1) }
    const menu: MenuDocument = { ...CORE_MENU, sections: [{ ...WORKFORCE, entries: [agents] }] }
    expect(activeMenuIds(menu, '/agents/12')).toEqual({ entryId: 'agents', childId: null })
    expect(resolveActiveChildId(menu, '/agents/skills')).toBe('agents/skills')
  })

  it.each(['/agents', '/agents/org-chart', '/documents/memory', '/tools', '/settings', '/nowhere'])(
    'leaves the active entry for %s as it was without sub-entries',
    (pathname) => {
      expect(resolveActiveEntryId(CORE_MENU, pathname)).toBe(resolveActiveEntryId(withoutChildren(CORE_MENU), pathname))
    },
  )

  it('reads no sub-entry from a menu served without them', () => {
    expect(activeMenuIds(withoutChildren(CORE_MENU), '/agents/org-chart')).toEqual({ entryId: 'agents', childId: null })
  })
})

describe('PRD-291 §4.10 — the menu kept on the device', () => {
  it('keeps a menu with sub-entries and reads it back whole', () => {
    keepMenu('ws-1', CORE_MENU)
    const kept = readKeptMenu('ws-1')
    expect(kept).toEqual(CORE_MENU)
    expect(entryOf(kept, 'kb')?.children).toEqual(KB_CHILDREN)
  })

  it('still reads a menu kept before sub-entries existed', () => {
    const old = withoutChildren(CORE_MENU)
    window.localStorage.setItem(keptMenuKey('ws-1'), JSON.stringify(old))
    expect(readKeptMenu('ws-1')).toEqual(old)
  })
})
