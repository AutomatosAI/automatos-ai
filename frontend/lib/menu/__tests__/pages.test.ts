/**
 * PRD-315 8.1, 8.2 — the pages the served menu leads to (../pages.ts): what ⌘K searches, and the name each address
 * goes by. Both read the menu the server sent, so a renamed entry is renamed and an entry not served is not listed.
 */
import { describe, expect, it } from 'vitest'

import { menuPageName, menuPages, searchMenuPages } from '../pages'
import type { MenuDocument } from '../types'
import { CMD_CHILDREN, CORE_MENU, KB_CHILDREN, MODULE_PAGES_SECTION, MODULE_SECTION, menuWithModule, menuWithout } from './menu-fixture'

const labelsFor = (query: string, menu: MenuDocument = CORE_MENU) => searchMenuPages(menuPages(menu), query).map((page) => page.label)

/** CORE_MENU with Tools & Integrations given another name, as a workspace may. */
const RENAMED: MenuDocument = {
  ...CORE_MENU,
  sections: CORE_MENU.sections.map((section) => ({
    ...section,
    entries: section.entries.map((entry) => (entry.id === 'tools' ? { ...entry, label: 'Connections' } : entry)),
  })),
}

describe('the pages', () => {
  it('is every entry and sub-entry of the menu, at its address; a page under an entry says which', () => {
    const pages = menuPages(CORE_MENU)
    const entries = [...CORE_MENU.sections.flatMap((section) => section.entries), ...CORE_MENU.footer]
    for (const entry of entries) {
      expect(pages).toContainEqual(expect.objectContaining({ label: entry.label, href: entry.href, under: null }))
      for (const child of entry.children ?? []) {
        expect(pages).toContainEqual(expect.objectContaining({ label: child.label, href: child.href, under: entry.label }))
      }
    }
  })

  it('gives every page an id of its own', () => {
    const ids = menuPages(menuWithModule(CORE_MENU)).map((page) => page.id)
    expect(new Set(ids).size).toBe(ids.length)
  })

  it('lists the pages inside an entry only while the entry is served', () => {
    expect(labelsFor('playbooks')).toContain('Playbooks')
    expect(labelsFor('explorer')).toEqual(['Explorer'])
    const without = menuWithout(CORE_MENU, ['assign', 'deliv', 'team'])
    expect(labelsFor('playbooks', without)).toEqual([])
    expect(labelsFor('explorer', without)).toEqual([])
    expect(labelsFor('team', without)).toEqual([])
  })

  it("names a module's pages by the module, unless its one page has the same name", () => {
    const paged = menuPages(menuWithModule(CORE_MENU, MODULE_PAGES_SECTION)).filter((page) => page.href.startsWith('/m/'))
    expect(paged.map(({ label, under }) => [label, under])).toEqual([['Overview', 'Example'], ['Incidents', 'Example']])
    expect(menuPages(menuWithModule(CORE_MENU, MODULE_SECTION)).find((page) => page.label === 'Example')?.under).toBeNull()
  })

  it('is empty while no menu is loaded', () => {
    expect(menuPages(null)).toEqual([])
  })
})

describe('searching them', () => {
  it('lists the pages whose name holds the query first, then those found by another of their names', () => {
    const found = labelsFor('knowledge')
    expect(found.slice(0, 2)).toEqual(['Knowledge Base', 'Knowledge Graph'])
    expect(found).toContain('Memory')
    expect(labelsFor('command board')).toEqual(['Board'])
    expect(labelsFor('incidents example', menuWithModule(CORE_MENU, MODULE_PAGES_SECTION))).toEqual(['Incidents'])
  })

  it('finds nothing for words no page is named by, and a renamed page only by its new name', () => {
    expect(labelsFor('conv')).toEqual([])
    expect(labelsFor('connections', RENAMED)).toEqual(['Connections'])
    expect(labelsFor('integrations', RENAMED)).toEqual([])
  })
})

describe('the name of an address', () => {
  it.each([
    ['/tools', null, 'Tools & Integrations'],
    ['/command-center/board', null, 'Board'],
    ['/agents/12/tools', null, 'Roster'],
    ['/playbooks', null, 'Assignments'],
    ['/assignments', null, 'Assignments'],
    ['/assignments', 'missions', 'Missions'],
    ['/deliverables', 'socials', 'Socials'],
    ['/deliverables', 'outputs', 'Deliverables'],
    ['/deliverables/explorer', null, 'Explorer'],
  ])('%s with tab %s is %s', (pathname, tab, name) => {
    expect(menuPageName(CORE_MENU, pathname, tab)).toBe(name)
  })

  it('is the sub-entry where a sub-entry is on the address of its entry', () => {
    expect(menuPageName(CORE_MENU, '/command-center', null)).toBe(CMD_CHILDREN[0].label)
    expect(menuPageName(CORE_MENU, '/documents', null)).toBe(KB_CHILDREN[0].label)
  })

  it('follows a rename, and is null for an address the menu does not cover', () => {
    expect(menuPageName(RENAMED, '/tools', null)).toBe('Connections')
    expect(menuPageName(CORE_MENU, '/looks', null)).toBeNull()
  })
})
