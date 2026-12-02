/**
 * PRD-288 §9.4 — the menu document is checked where it enters the browser (the server's answer
 * and the copy kept on the device): an `automatos-menu/v1` document of the right shape is read as
 * it is, frozen; anything else is refused whole, and no href but a path inside the app (or https,
 * for an external entry) gets through.
 */
import { describe, expect, it } from 'vitest'

import { parseMenuDocument } from '../parse'
import { CORE_MENU, MODULE_SECTION, menuWithModule } from './menu-fixture'

/** A copy of core's menu with the first entry's fields replaced. */
function withFirstEntry(fields: Record<string, unknown>): unknown {
  const [operations, ...rest] = CORE_MENU.sections
  const [first, ...others] = operations.entries
  return { ...CORE_MENU, sections: [{ ...operations, entries: [{ ...first, ...fields }, ...others] }, ...rest] }
}

describe('PRD-288 §9.4 — reading the menu document', () => {
  it("reads core's menu and a module's section as they are, frozen", () => {
    const served = JSON.parse(JSON.stringify(menuWithModule(CORE_MENU)))
    const menu = parseMenuDocument(served)
    expect(menu).toEqual(menuWithModule(CORE_MENU))
    expect(menu?.sections[menu.sections.length - 1].module).toEqual(MODULE_SECTION.module)
    expect(Object.isFrozen(menu)).toBe(true)
    expect(Object.isFrozen(menu?.sections[0].entries[0])).toBe(true)
  })

  it('keeps only the fields the document defines', () => {
    const menu = parseMenuDocument(withFirstEntry({ extra: 'ignored' }))
    expect(menu?.sections[0].entries[0]).not.toHaveProperty('extra')
  })

  it.each([
    ['not an object', 'menu'],
    ['null', null],
    ['an array', []],
    ['another schema', { ...CORE_MENU, schema: 'automatos-menu/v2' }],
    ['no sections', { schema: CORE_MENU.schema, footer: CORE_MENU.footer }],
    ['no footer', { schema: CORE_MENU.schema, sections: CORE_MENU.sections }],
    ['a section with no entries list', { ...CORE_MENU, sections: [{ ...CORE_MENU.sections[0], entries: null }] }],
    ['a section whose module is the wrong shape', { ...CORE_MENU, sections: [{ ...MODULE_SECTION, module: { id: 'automatos.example' } }] }],
  ])('refuses %s', (_label, value) => {
    expect(parseMenuDocument(value)).toBeNull()
  })

  it.each([
    ['a missing label', { label: undefined }],
    ['a numeric id', { id: 7 }],
    ['an empty id', { id: '' }],
    ['a non-boolean external flag', { external: 'no' }],
    ['a match that is not a list', { match: '/chat' }],
    ['a match prefix outside the app', { match: ['chat'] }],
    ['a javascript: link', { href: 'javascript:alert(1)' }],
    ['a protocol-relative link', { href: '//evil.example' }],
    ['an https link not marked external', { href: 'https://docs.automatos.app' }],
    ['an external entry with a plain http link', { href: 'http://docs.automatos.app', external: true }],
  ])('refuses the whole document for an entry with %s', (_label, fields) => {
    expect(parseMenuDocument(withFirstEntry(fields))).toBeNull()
  })
})
