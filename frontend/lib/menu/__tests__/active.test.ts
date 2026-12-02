/**
 * PRD-288 §9.4 — the one resolver over the served `match` prefixes. It gives the answers
 * `resolveActiveMenuId` (the deleted lib/studio-menu.ts) gave for every path its tests used, and
 * for each special case it had (chat threads, mission detail and Playbooks under Assignments,
 * execution detail under Command Centre, every /admin page under Workspace Admin, Settings' pages).
 * It replaces lib/__tests__/studio-menu-consistency.test.ts's "execution detail under Command
 * Center" case and the theme SDK's resolver case.
 */
import { describe, expect, it } from 'vitest'

import { menuEntries, resolveActiveEntryId } from '../active'
import type { MenuDocument } from '../types'
import { CORE_MENU, MODULE_SECTION, menuWithModule } from './menu-fixture'

function prefixMenu(match: readonly string[]): MenuDocument {
  const entry = { ...MODULE_SECTION.entries[0], id: 'x', match }
  return { ...CORE_MENU, sections: [{ ...MODULE_SECTION, entries: [entry] }], footer: [] }
}

describe("PRD-288 §9.4 — the active entry, from the served match prefixes", () => {
  it.each([
    ['/chat', 'chat'],
    ['/chat/123', 'chat'],
    ['/command-center', 'cmd'],
    ['/activity/execution/42', 'cmd'],
    ['/assignments', 'assign'],
    ['/missions/7', 'assign'],
    ['/playbooks', 'assign'],
    ['/playbooks/12/edit', 'assign'],
    ['/deliverables', 'deliv'],
    ['/deliverables/explorer', 'deliv'],
    ['/agents', 'agents'],
    ['/tools', 'tools'],
    ['/documents', 'kb'],
    ['/marketplace', 'market'],
    ['/marketplace/widgets/3', 'market'],
    ['/team', 'team'],
    ['/analytics', 'analytics'],
    ['/admin/workspaces', 'admin'],
    ['/admin/themes', 'admin'],
    ['/settings', 'settings'],
    ['/settings/profile', 'settings'],
  ])('%s is %s', (pathname, id) => {
    expect(resolveActiveEntryId(CORE_MENU, pathname)).toBe(id)
  })

  it.each(['/nowhere', '/', '/missions'])('%s belongs to no entry', (pathname) => {
    expect(resolveActiveEntryId(CORE_MENU, pathname)).toBeNull()
  })

  it("marks a module's entry on its page and the pages under it", () => {
    const menu = menuWithModule(CORE_MENU)
    expect(resolveActiveEntryId(menu, '/m/automatos/example')).toBe('automatos.example')
    expect(resolveActiveEntryId(menu, '/m/automatos/example/records/1')).toBe('automatos.example')
    expect(resolveActiveEntryId(menu, '/m/automatos/examples')).toBeNull()
  })

  it('matches at a path-segment boundary, and by plain prefix when the prefix ends in /', () => {
    expect(resolveActiveEntryId(prefixMenu(['/team']), '/teams')).toBeNull()
    expect(resolveActiveEntryId(prefixMenu(['/team']), '/team/x')).toBe('x')
    expect(resolveActiveEntryId(prefixMenu(['/missions/']), '/missions/7')).toBe('x')
    expect(resolveActiveEntryId(prefixMenu(['/missions/']), '/missions')).toBeNull()
  })

  it('gives the longest matching prefix when two entries match', () => {
    const outer = { ...MODULE_SECTION.entries[0], id: 'outer', match: ['/m'] }
    const inner = { ...MODULE_SECTION.entries[0], id: 'inner', match: ['/m/automatos/example'] }
    const menu: MenuDocument = { ...CORE_MENU, sections: [{ ...MODULE_SECTION, entries: [outer, inner] }] }
    expect(resolveActiveEntryId(menu, '/m/automatos/example/1')).toBe('inner')
    expect(resolveActiveEntryId(menu, '/m/other')).toBe('outer')
  })

  it('lists every entry, sections in order, then the footer', () => {
    expect(menuEntries(CORE_MENU).map((e) => e.id)).toEqual([
      'chat', 'cmd', 'assign', 'deliv', 'agents', 'tools', 'kb', 'market', 'team', 'analytics', 'admin', 'docs', 'settings',
    ])
  })
})
