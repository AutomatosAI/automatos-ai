/**
 * PRD-288 §9.4 — the one resolver over the served `match` prefixes. It gives the answers
 * `resolveActiveMenuId` (the deleted lib/studio-menu.ts) gave for every path its tests used, and
 * for each special case it had (chat threads, mission detail and Playbooks under Assignments,
 * execution detail under Command Centre, every /admin page under Workspace Admin, Settings' pages).
 * It replaces lib/__tests__/studio-menu-consistency.test.ts's "execution detail under Command
 * Center" case and the theme SDK's resolver case.
 */
import { describe, expect, it } from 'vitest'

import { isOnPrefix, menuEntries, resolveActiveEntryId } from '../active'
import { SETTINGS_LINK_DESCRIPTION, isSettingsPath } from '../settings-link'
import { SETTINGS_HREF } from '@/lib/settings/sections'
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
    ['/settings/api-keys', 'settings'],
    ['/settings/cloud-sync', 'settings'],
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

  it('highlights the matching plural module menu item when viewing a singular child detail page', () => {
    const base = MODULE_SECTION.entries[0]
    const modulePagesSection = {
      ...MODULE_SECTION,
      entries: [
        { ...base, id: 'acme.ops/incidents', label: 'Incidents', href: '/m/acme/ops', match: ['/m/acme/ops'] },
        { ...base, id: 'acme.ops/services', label: 'Services', href: '/m/acme/ops/services', match: ['/m/acme/ops/services'] },
        { ...base, id: 'acme.ops/postmortems', label: 'Postmortems', href: '/m/acme/ops/postmortems', match: ['/m/acme/ops/postmortems'] },
        { ...base, id: 'acme.ops/policies', label: 'Policies', href: '/m/acme/ops/policies', match: ['/m/acme/ops/policies'] },
        { ...base, id: 'acme.ops/statuses', label: 'Statuses', href: '/m/acme/ops/statuses', match: ['/m/acme/ops/statuses'] },
      ],
    }
    const menu: MenuDocument = { ...CORE_MENU, sections: [...CORE_MENU.sections, modulePagesSection] }
    expect(resolveActiveEntryId(menu, '/m/acme/ops/service')).toBe('acme.ops/services')
    expect(resolveActiveEntryId(menu, '/m/acme/ops/service/edit')).toBe('acme.ops/services')
    expect(resolveActiveEntryId(menu, '/m/acme/ops/postmortem')).toBe('acme.ops/postmortems')
    expect(resolveActiveEntryId(menu, '/m/acme/ops/policy')).toBe('acme.ops/policies')
    expect(resolveActiveEntryId(menu, '/m/acme/ops/status')).toBe('acme.ops/statuses')
    expect(resolveActiveEntryId(menu, '/m/acme/ops/incident')).toBe('acme.ops/incidents')
    expect(resolveActiveEntryId(menu, '/m/acme/ops/nowhere')).toBe('acme.ops/incidents')

    // An explicit exact match still takes precedence over singular-plural matching.
    const withExact: MenuDocument = {
      ...CORE_MENU,
      sections: [
        ...CORE_MENU.sections,
        {
          ...modulePagesSection,
          entries: [
            ...modulePagesSection.entries,
            { ...base, id: 'acme.ops/service-exact', label: 'Service', href: '/m/acme/ops/service', match: ['/m/acme/ops/service'] },
          ],
        },
      ],
    }
    expect(resolveActiveEntryId(withExact, '/m/acme/ops/service')).toBe('acme.ops/service-exact')
  })

  it('says whether a path is on a prefix or under it, by the same rule', () => {
    expect(isOnPrefix('/settings', '/settings')).toBe(true)
    expect(isOnPrefix('/settings/models', '/settings')).toBe(true)
    expect(isOnPrefix('/settingsx', '/settings')).toBe(false)
    expect(isOnPrefix('/missions', '/missions/')).toBe(false)
    expect(isOnPrefix(null, '/settings')).toBe(false)
  })

  it.each(['/settings', '/settings/profile', '/settings/blocked-actions', '/settings/models'])(
    "PRD-293 §4.4: the classic menus' own Settings link is lit on %s",
    (pathname) => {
      expect(isSettingsPath(pathname)).toBe(true)
    },
  )

  it.each(['/', '/chat', '/settingsx', '/admin/settings'])("leaves the classic menus' Settings link unlit on %s", (pathname) => {
    expect(isSettingsPath(pathname)).toBe(false)
  })

  it("gives the classic menus' Settings link the served entry's address and description", () => {
    const served = CORE_MENU.footer.find((entry) => entry.id === 'settings')
    expect(served?.href).toBe(SETTINGS_HREF)
    expect(served?.description).toBe(SETTINGS_LINK_DESCRIPTION)
  })

  it('lists every entry, sections in order, then the footer', () => {
    expect(menuEntries(CORE_MENU).map((e) => e.id)).toEqual([
      'chat', 'cmd', 'assign', 'deliv', 'agents', 'tools', 'kb', 'market', 'team', 'analytics', 'admin', 'docs', 'settings',
    ])
  })
})
