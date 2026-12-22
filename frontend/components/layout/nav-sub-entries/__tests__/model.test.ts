/**
 * PRD-291 §4.10 — what the menus draw for an entry and its sub-entries (model.ts): which group is
 * open, which entry or sub-entry is the page, the parent's "holds the page" mark, and that an entry
 * without sub-entries (a module's included) is drawn as before. The active ids come from
 * `activeMenuIds`, as the menus take them.
 */
import { describe, expect, it } from 'vitest'

import { activeMenuIds } from '@/lib/menu/active'
import { AGENTS_CHILDREN, CORE_MENU, KB_CHILDREN, MODULE_SECTION, WORKFORCE } from '@/lib/menu/__tests__/menu-fixture'
import type { MenuEntry } from '@/lib/menu/types'
import { groupToggleName, railEntryName } from '../copy'
import {
  choicesOnEntryChange,
  navEntryView,
  navEntryViews,
  NO_ACTIVE_IDS,
  NO_CHOICES,
  withChoice,
  type NavEntryView,
} from '../model'

function entry(id: string): MenuEntry {
  const found = WORKFORCE.entries.find((e) => e.id === id)
  if (!found) throw new Error(`no fixture entry ${id}`)
  return found
}

function viewsAt(pathname: string, choices = NO_CHOICES): Record<string, NavEntryView> {
  const views = navEntryViews(WORKFORCE.entries, activeMenuIds(CORE_MENU, pathname), choices)
  return Object.fromEntries(views.map((view) => [view.entry.id, view]))
}

function pageIds(view: NavEntryView): string[] {
  return view.subEntries.filter((sub) => sub.isPage).map((sub) => sub.child.id)
}

describe('navEntryView: an entry with sub-entries', () => {
  it('is open, holds the page and is not the page on one of its sub-pages; only that sub-entry is the page', () => {
    const { agents, kb } = viewsAt('/agents/org-chart')
    expect(agents).toMatchObject({ hasSubEntries: true, open: true, holdsPage: true, isPage: false })
    expect(pageIds(agents)).toEqual(['agents/org-chart'])
    expect(kb).toMatchObject({ open: false, holdsPage: false, isPage: false })
    expect(pageIds(kb)).toEqual([])
  })

  it("marks Roster on an agent's page and on the Roster", () => {
    for (const path of ['/agents', '/agents/12', '/agents/new']) {
      expect(pageIds(viewsAt(path).agents), path).toEqual(['agents/roster'])
    }
  })

  it('marks the Knowledge Base sub-entry the address names', () => {
    expect(pageIds(viewsAt('/documents/memory').kb)).toEqual(['kb/memory'])
    expect(pageIds(viewsAt('/documents').kb)).toEqual(['kb/documents'])
  })

  it('sends its name to its first sub-entry, and lists its sub-entries in the served order', () => {
    const { agents, kb } = viewsAt('/chat')
    expect(agents.href).toBe(AGENTS_CHILDREN[0].href)
    expect(kb.href).toBe(KB_CHILDREN[0].href)
    expect(kb.subEntries.map((sub) => sub.child.href)).toEqual(KB_CHILDREN.map((child) => child.href))
  })

  it("is closed away from its pages, opens on the person's choice, and closes on it even on its own page", () => {
    expect(viewsAt('/chat').agents.open).toBe(false)
    expect(viewsAt('/chat', withChoice(NO_CHOICES, 'agents', true)).agents.open).toBe(true)
    expect(viewsAt('/agents/skills', withChoice(NO_CHOICES, 'agents', false)).agents.open).toBe(false)
  })

  it('opening one group does not close another', () => {
    const both = withChoice(withChoice(NO_CHOICES, 'agents', true), 'kb', true)
    const { agents, kb } = viewsAt('/chat', both)
    expect([agents.open, kb.open]).toEqual([true, true])
    expect(viewsAt('/agents', withChoice(NO_CHOICES, 'kb', true)).agents.open).toBe(true)
  })

  it('takes the fill itself only when the address matches none of its sub-entries', () => {
    const view = navEntryView(entry('agents'), { entryId: 'agents', childId: null }, NO_CHOICES)
    expect(view).toMatchObject({ isPage: true, holdsPage: false, open: true })
  })
})

describe('navEntryView: an entry without sub-entries is drawn as before', () => {
  it('has no group, keeps its own address, and is the page when active, whatever the choices say', () => {
    const tools = navEntryView(entry('tools'), activeMenuIds(CORE_MENU, '/tools/x'), withChoice(NO_CHOICES, 'tools', true))
    expect(tools).toMatchObject({ hasSubEntries: false, open: false, isPage: true, holdsPage: false, href: '/tools' })
    expect(tools.subEntries).toEqual([])
  })

  it("draws a module's entry as served", () => {
    const [moduleEntry] = MODULE_SECTION.entries
    const view = navEntryView(moduleEntry, NO_ACTIVE_IDS, NO_CHOICES)
    expect(view).toMatchObject({ hasSubEntries: false, open: false, isPage: false, href: moduleEntry.href })
  })
})

describe('the choices', () => {
  it('withChoice returns new choices and leaves the old ones as they were', () => {
    const before = withChoice(NO_CHOICES, 'kb', true)
    const after = withChoice(before, 'agents', false)
    expect(before).toEqual({ kb: true })
    expect(after).toEqual({ kb: true, agents: false })
  })

  it("choicesOnEntryChange drops only the choice of the entry now holding the page, so it opens by itself", () => {
    const choices = withChoice(withChoice(NO_CHOICES, 'agents', false), 'kb', true)
    expect(choicesOnEntryChange(choices, 'agents')).toEqual({ kb: true })
    expect(choices).toEqual({ agents: false, kb: true })
    expect(choicesOnEntryChange(choices, 'chat')).toBe(choices)
    expect(choicesOnEntryChange(choices, null)).toBe(choices)
  })

  it('a closed group stays closed within its pages and opens by itself again when the person comes back to it', () => {
    // Closed on the Roster; the menu calls choicesOnEntryChange only when the active entry changes.
    const closed = withChoice(NO_CHOICES, 'agents', false)
    expect(viewsAt('/agents', closed).agents.open).toBe(false)
    // /agents/12 is still Agent Management's: no change of entry, so the choice holds.
    expect(activeMenuIds(CORE_MENU, '/agents/12').entryId).toBe('agents')
    expect(viewsAt('/agents/12', closed).agents.open).toBe(false)
    // To /documents: the entry changes to Knowledge Base, which opens by itself; Agent Management's choice is kept.
    const onKb = choicesOnEntryChange(closed, 'kb')
    const atDocuments = viewsAt('/documents', onKb)
    expect([atDocuments.kb.open, atDocuments.agents.open]).toEqual([true, false])
    // Back to /agents: the entry changes again, so Agent Management drops the choice and opens by itself.
    expect(viewsAt('/agents', choicesOnEntryChange(onKb, 'agents')).agents.open).toBe(true)
  })
})

describe('the words', () => {
  it('names the chevron by what it does, and a rail icon by its label and the page it holds', () => {
    expect(groupToggleName('Agent Management', false)).toBe('Show Agent Management pages')
    expect(groupToggleName('Agent Management', true)).toBe('Hide Agent Management pages')
    expect(railEntryName('Knowledge Base', false)).toBe('Knowledge Base')
    expect(railEntryName('Knowledge Base', true)).toBe('Knowledge Base, current section')
  })
})
