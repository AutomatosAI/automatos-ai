/**
 * PRD-288 §10.4 — which built-in page an address under /m/<namespace>/<slug>/ opens
 * (lib/modules/module-pages.ts), and the menu core serves for a module's pages, as the browser reads
 * it: one entry for each page in the menu, active on its own page and the pages under it, the
 * longer match winning.
 */
import { describe, expect, it } from 'vitest'

import { resolveActiveEntryId } from '@/lib/menu/active'
import { parseMenuDocument } from '@/lib/menu/parse'
import { CORE_MENU, MODULE_PAGES_SECTION, menuWithModule } from '@/lib/menu/__tests__/menu-fixture'

import { builtInPageAt, builtInPagesOf, pagePathOf } from '../module-pages'
import type { ModulePart } from '../types'
import { EXAMPLE_PAGES, MODULE_ID, PARTS_WITH_PAGES, ROWS_BY_STATE, moduleRow, rowWithPages } from './module-row-fixture'

describe('PRD-288 §10.4 — the page path an address names', () => {
  it('joins the rest of the address, and reads none as the module’s own page', () => {
    expect(pagePathOf(['incidents', 'timeline'])).toBe('incidents/timeline')
    expect(pagePathOf(['incidents'])).toBe('incidents')
    expect(pagePathOf([])).toBe('')
    expect(pagePathOf(undefined)).toBe('')
    expect(pagePathOf('incidents')).toBe('incidents')
  })
})

describe('PRD-288 §10.4 — the built-in page at a path', () => {
  it('finds the module’s own page, a page under it and a nested one, by path', () => {
    const row = rowWithPages()
    expect(builtInPageAt(row, '')?.id).toBe('overview')
    expect(builtInPageAt(row, 'incidents')?.id).toBe('incident')
    expect(builtInPageAt(row, 'incidents/timeline')?.id).toBe('timeline')
    expect(builtInPagesOf(row)).toEqual(EXAMPLE_PAGES)
  })

  it('finds none for a path no page names', () => {
    const row = rowWithPages()
    expect(builtInPageAt(row, 'nowhere')).toBeNull()
    expect(builtInPageAt(row, 'incidents/')).toBeNull()
    expect(builtInPageAt(row, 'Incidents')).toBeNull()
  })

  it('finds none in a row from an older server, which sends no pages field', () => {
    expect(ROWS_BY_STATE.on.parts.every((part) => !('pages' in part))).toBe(true)
    expect(builtInPagesOf(ROWS_BY_STATE.on)).toEqual([])
    expect(builtInPageAt(ROWS_BY_STATE.on, '')).toBeNull()
  })

  it('counts only a built-in part’s pages, and skips an entry that is not a page', () => {
    const dataScreens: ModulePart = { socket: 'screens', form: 'data', files: ['screens.json'], left_out_for: null, pages: EXAMPLE_PAGES }
    expect(builtInPageAt(moduleRow({ parts: [dataScreens] }), '')).toBeNull()
    const junk = { ...PARTS_WITH_PAGES[1], pages: [null, { id: 7 }, EXAMPLE_PAGES[1]] } as unknown as ModulePart
    expect(builtInPagesOf(moduleRow({ parts: [junk] }))).toEqual([EXAMPLE_PAGES[1]])
  })
})

describe('PRD-288 §10.4 — the pages of a part that is left out', () => {
  const leftOut: ModulePart = { ...PARTS_WITH_PAGES[1], left_out_for: 'acme.maps' }

  it('are not listed, and no path finds them', () => {
    const row = moduleRow({ parts: [PARTS_WITH_PAGES[0], leftOut] })
    expect(builtInPagesOf(row)).toEqual([])
    expect(builtInPageAt(row, '')).toBeNull()
    expect(builtInPageAt(row, 'incidents')).toBeNull()
  })

  it('leave the pages of a part that is in as they were', () => {
    const other: ModulePart = { ...PARTS_WITH_PAGES[1], socket: 'more', pages: [{ id: 'extra', path: 'extra', label: 'Extra', menu: false, href: '/m/automatos/example/extra' }] }
    const row = moduleRow({ parts: [leftOut, other] })
    expect(builtInPagesOf(row).map((page) => page.id)).toEqual(['extra'])
    expect(builtInPageAt(row, 'extra')?.id).toBe('extra')
    expect(builtInPageAt(row, 'incidents')).toBeNull()
    expect(builtInPagesOf(rowWithPages())).toEqual(EXAMPLE_PAGES)
  })

  it('are read as in when an older server sends no left_out_for', () => {
    const noField = { ...PARTS_WITH_PAGES[1], left_out_for: undefined } as unknown as ModulePart
    expect(builtInPagesOf(moduleRow({ parts: [noField] }))).toEqual(EXAMPLE_PAGES)
  })
})

describe("PRD-288 §10.4 — the menu core serves for a module's pages", () => {
  const menu = menuWithModule(CORE_MENU, MODULE_PAGES_SECTION)

  it('has one entry for each page in the menu, in the manifest’s order, each <module id>/<page id>', () => {
    const inMenu = EXAMPLE_PAGES.filter((page) => page.menu)
    expect(MODULE_PAGES_SECTION.entries.map((entry) => [entry.id, entry.label, entry.href, entry.match])).toEqual(
      inMenu.map((page) => [`${MODULE_ID}/${page.id}`, page.label, page.href, [page.href]]),
    )
  })

  it('is read as served', () => {
    expect(parseMenuDocument(JSON.parse(JSON.stringify(menu)))).toEqual(menu)
  })

  it('marks each entry on its own page and the pages under it, the longer match winning', () => {
    expect(resolveActiveEntryId(menu, '/m/automatos/example')).toBe(`${MODULE_ID}/overview`)
    expect(resolveActiveEntryId(menu, '/m/automatos/example/incidents')).toBe(`${MODULE_ID}/incident`)
    expect(resolveActiveEntryId(menu, '/m/automatos/example/incidents/timeline')).toBe(`${MODULE_ID}/incident`)
    expect(resolveActiveEntryId(menu, '/m/automatos/example/nowhere')).toBe(`${MODULE_ID}/overview`)
  })
})
