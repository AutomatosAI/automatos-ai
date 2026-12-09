/**
 * PRD-288 §10.4 and §11.5 — which page an address under /m/<namespace>/<slug>/ opens, and of which kind
 * (lib/modules/module-pages.ts), and the menu core serves for a module's pages, as the browser reads
 * it: one entry for each page in the menu, active on its own page and the pages under it, the
 * longer match winning.
 */
import { describe, expect, it } from 'vitest'

import { resolveActiveEntryId } from '@/lib/menu/active'
import { parseMenuDocument } from '@/lib/menu/parse'
import { CORE_MENU, MODULE_PAGES_SECTION, menuWithModule } from '@/lib/menu/__tests__/menu-fixture'

import { modulePageAt, modulePagesOf, pagePathOf, type KindedPage } from '../module-pages'
import type { ModulePart, ModulePartPage } from '../types'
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

/** The example pages as built-in pages, the kind a built-in part gives them. */
function builtIn(pages: readonly ModulePartPage[]): KindedPage[] {
  return pages.map((page) => ({ kind: 'built-in' as const, page }))
}

function idsOf(pages: readonly KindedPage[]): string[] {
  return pages.map(({ page }) => page.id)
}

describe('PRD-288 §10.4 — the built-in page at a path', () => {
  it('finds the module’s own page, a page under it and a nested one, by path', () => {
    const row = rowWithPages()
    expect(modulePageAt(row, '')).toEqual({ kind: 'built-in', page: EXAMPLE_PAGES[0] })
    expect(modulePageAt(row, 'incidents')).toEqual({ kind: 'built-in', page: EXAMPLE_PAGES[1] })
    expect(modulePageAt(row, 'incidents/timeline')).toEqual({ kind: 'built-in', page: EXAMPLE_PAGES[2] })
    expect(modulePagesOf(row)).toEqual(builtIn(EXAMPLE_PAGES))
  })

  it('finds none for a path no page names', () => {
    const row = rowWithPages()
    expect(modulePageAt(row, 'nowhere')).toBeNull()
    expect(modulePageAt(row, 'incidents/')).toBeNull()
    expect(modulePageAt(row, 'Incidents')).toBeNull()
  })

  it('finds none in a row from an older server, which sends no pages field', () => {
    expect(ROWS_BY_STATE.on.parts.every((part) => !('pages' in part))).toBe(true)
    expect(modulePagesOf(ROWS_BY_STATE.on)).toEqual([])
    expect(modulePageAt(ROWS_BY_STATE.on, '')).toBeNull()
  })

  it('counts only a screens part’s pages, and skips an entry that is not a page', () => {
    const dataRecords: ModulePart = { socket: 'records', form: 'data', files: ['records.json'], left_out_for: null, pages: EXAMPLE_PAGES }
    const serviceScreens: ModulePart = { socket: 'screens', form: 'service', files: [], left_out_for: null, pages: EXAMPLE_PAGES }
    expect(modulePageAt(moduleRow({ parts: [dataRecords] }), '')).toBeNull()
    expect(modulePageAt(moduleRow({ parts: [serviceScreens] }), '')).toBeNull()
    expect(modulePagesOf(moduleRow({ parts: [dataRecords, serviceScreens] }))).toEqual([])
    const junk = { ...PARTS_WITH_PAGES[1], pages: [null, { id: 7 }, EXAMPLE_PAGES[1]] } as unknown as ModulePart
    expect(modulePagesOf(moduleRow({ parts: [junk] }))).toEqual(builtIn([EXAMPLE_PAGES[1]]))
  })
})

describe('PRD-288 §11.5 — the described pages of a data screens part', () => {
  const described: readonly ModulePartPage[] = [
    { id: 'incidents', path: 'incidents', label: 'Incidents', menu: true, href: '/m/automatos/example/incidents', document: 'pages/incidents.json' },
    { id: 'incident', path: 'incident', label: 'Incident', menu: false, href: '/m/automatos/example/incident', document: 'pages/incident.json' },
  ]
  const dataScreens: ModulePart = { socket: 'screens', form: 'data', files: ['pages/incidents.json', 'pages/incident.json'], left_out_for: null, pages: described }

  it('are described pages, found by path', () => {
    const row = moduleRow({ parts: [dataScreens] })
    expect(modulePageAt(row, 'incidents')).toEqual({ kind: 'described', page: described[0] })
    expect(modulePageAt(row, 'incident')).toEqual({ kind: 'described', page: described[1] })
    expect(modulePageAt(row, '')).toBeNull()
  })

  it('sit beside a built-in part’s pages, each with its own kind, in the manifest’s order', () => {
    const builtInPart: ModulePart = { ...PARTS_WITH_PAGES[1], pages: [EXAMPLE_PAGES[0]] }
    const row = moduleRow({ parts: [builtInPart, dataScreens] })
    expect(modulePagesOf(row).map(({ kind, page }) => [kind, page.id])).toEqual([
      ['built-in', 'overview'], ['described', 'incidents'], ['described', 'incident'],
    ])
    expect(modulePageAt(row, '')?.kind).toBe('built-in')
    expect(modulePageAt(row, 'incident')?.kind).toBe('described')
  })

  it('are not drawn while the part is left out', () => {
    const row = moduleRow({ parts: [{ ...dataScreens, left_out_for: 'acme.maps' }] })
    expect(modulePagesOf(row)).toEqual([])
    expect(modulePageAt(row, 'incidents')).toBeNull()
  })
})

describe('PRD-288 §10.4 — the pages of a part that is left out', () => {
  const leftOut: ModulePart = { ...PARTS_WITH_PAGES[1], left_out_for: 'acme.maps' }

  it('are not listed, and no path finds them', () => {
    const row = moduleRow({ parts: [PARTS_WITH_PAGES[0], leftOut] })
    expect(modulePagesOf(row)).toEqual([])
    expect(modulePageAt(row, '')).toBeNull()
    expect(modulePageAt(row, 'incidents')).toBeNull()
  })

  it('leave the pages of a part that is in as they were', () => {
    const other: ModulePart = { ...PARTS_WITH_PAGES[1], socket: 'more', pages: [{ id: 'extra', path: 'extra', label: 'Extra', menu: false, href: '/m/automatos/example/extra' }] }
    const row = moduleRow({ parts: [leftOut, other] })
    expect(idsOf(modulePagesOf(row))).toEqual(['extra'])
    expect(modulePageAt(row, 'extra')?.page.id).toBe('extra')
    expect(modulePageAt(row, 'incidents')).toBeNull()
    expect(modulePagesOf(rowWithPages())).toEqual(builtIn(EXAMPLE_PAGES))
  })

  it('are read as in when an older server sends no left_out_for', () => {
    const noField = { ...PARTS_WITH_PAGES[1], left_out_for: undefined } as unknown as ModulePart
    expect(modulePagesOf(moduleRow({ parts: [noField] }))).toEqual(builtIn(EXAMPLE_PAGES))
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
    expect(resolveActiveEntryId(menu, '/m/automatos/example/incident')).toBe(`${MODULE_ID}/incident`)
    expect(resolveActiveEntryId(menu, '/m/automatos/example/incidents/timeline')).toBe(`${MODULE_ID}/incident`)
    expect(resolveActiveEntryId(menu, '/m/automatos/example/nowhere')).toBe(`${MODULE_ID}/overview`)
  })
})
