/**
 * PRD-300 §5.13 (US-207, US-211) — core serves the Dashboards entry with the icon name `gauge` and the icon key
 * `nav_dashboards`, only while the install has dashboards switched on (orchestrator/services/core_menu/entries.py).
 * The browser draws lucide's Gauge for it, reads it as any served entry, and makes it the active entry on
 * /dashboards, on a dashboard's own page and on the components page.
 */
import { describe, expect, it } from 'vitest'
import { Box, Gauge } from 'lucide-react'

import { ICON_GROUPS } from '@/components/settings/sections/icons/copy'

import { menuEntries, resolveActiveEntryId } from '../active'
import { menuIcon } from '../icons'
import { parseMenuDocument } from '../parse'
import { CORE_MENU, DASHBOARDS_ENTRY, menuWithDashboards } from './menu-fixture'

const WITH_DASHBOARDS = menuWithDashboards(CORE_MENU)

describe('PRD-300 — the Dashboards entry', () => {
  it('maps the served name gauge to Gauge, not the Box a name it does not know draws', () => {
    expect(menuIcon('gauge')).toBe(Gauge)
    expect(menuIcon('gauge')).not.toBe(Box)
  })

  it('reads the served entry as it is, straight after Command Center', () => {
    const menu = parseMenuDocument(WITH_DASHBOARDS)
    expect(menu).not.toBeNull()
    const ids = menu?.sections[0].entries.map((entry) => entry.id)
    expect(ids?.slice(0, 3)).toEqual(['chat', 'cmd', 'dashboards'])
    expect(menu?.sections[0].entries[2]).toEqual(DASHBOARDS_ENTRY)
  })

  it.each([
    ['/dashboards', 'dashboards'],
    ['/dashboards/6f1c0d2a', 'dashboards'],
    ['/dashboards/components', 'dashboards'],
    ['/dashboardsx', null],
  ])('makes %s active on %s', (path, expected) => {
    expect(resolveActiveEntryId(WITH_DASHBOARDS, path)).toBe(expected)
  })

  it('is not in the menu served with the switch off', () => {
    expect(menuEntries(CORE_MENU).some((entry) => entry.href === '/dashboards')).toBe(false)
  })

  it('lets an admin give the entry an icon of their own, by its icon key', () => {
    const sidebar = ICON_GROUPS.find((group) => group.id === 'sidebar')
    expect(sidebar?.places.map((place) => place.id)).toContain(DASHBOARDS_ENTRY.icon_key)
  })
})
