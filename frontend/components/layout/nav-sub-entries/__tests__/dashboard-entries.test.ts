/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — the saved dashboards as the Dashboards entry's
 * sub-entries: one for each dashboard this person may open, in the list's order, each going to its own page, then
 * "New dashboard" for a manager (never for anyone else). With nothing saved there are none, so the entry goes to the
 * Dashboards page. The served menu is never changed in place, and a menu without the entry is left as it is. The
 * active ids follow: a dashboard's page is its sub-entry, the new dashboard's page is "New dashboard".
 */
import { describe, expect, it } from 'vitest'

import { RECORD } from '@/lib/dashboards/__tests__/fixtures'
import { NEW_DASHBOARD } from '@/lib/dashboards/labels-at-rest'
import type { DashboardListItem } from '@/lib/dashboards/types'
import { activeMenuIds } from '@/lib/menu/active'
import { CORE_MENU, menuWithDashboards } from '@/lib/menu/__tests__/menu-fixture'

import { NO_DASHBOARD_CHILDREN, dashboardChildren, withDashboardChildren } from '../dashboard-entries'
import { navEntryView, NO_CHOICES } from '../model'

function item(id: string, title: string): DashboardListItem {
  return { ...RECORD, id, title, shown: true, waiting: false, can_approve: false }
}

const ORDERS = item('d-orders', 'Orders this week')
const SPEND = item('d-spend', 'Spend')

describe('the dashboards’ sub-entries', () => {
  it('lists each dashboard by its title, in the list’s order, going to its own page, then New dashboard for a manager', () => {
    const children = dashboardChildren([ORDERS, SPEND], true)
    expect(children.map((child) => [child.id, child.label, child.href])).toEqual([
      ['dashboards/d-orders', 'Orders this week', '/dashboards/d-orders'],
      ['dashboards/d-spend', 'Spend', '/dashboards/d-spend'],
      ['dashboards/new', NEW_DASHBOARD, '/dashboards/new'],
    ])
    expect(children[0].match).toEqual(['/dashboards/d-orders'])
  })

  it('gives anyone who is not a manager the dashboards and no New dashboard', () => {
    expect(dashboardChildren([ORDERS], false).map((child) => child.label)).toEqual(['Orders this week'])
  })

  it('has none while nothing is saved, so the entry goes to the Dashboards page', () => {
    expect(dashboardChildren([], true)).toBe(NO_DASHBOARD_CHILDREN)
    const menu = menuWithDashboards(CORE_MENU)
    expect(withDashboardChildren(menu, NO_DASHBOARD_CHILDREN)).toBe(menu)
  })

  it('gives the served Dashboards entry its sub-entries in a new menu, leaving the served one as it was', () => {
    const served = menuWithDashboards(CORE_MENU)
    const before = JSON.stringify(served)
    const menu = withDashboardChildren(served, dashboardChildren([ORDERS, SPEND], true))
    const entry = menu.sections[0].entries.find((one) => one.id === 'dashboards')
    expect(entry?.children?.map((child) => child.href)).toEqual(['/dashboards/d-orders', '/dashboards/d-spend', '/dashboards/new'])
    expect(JSON.stringify(served)).toBe(before)
    expect(menu.sections[0].entries.find((one) => one.id === 'cmd')).toBe(served.sections[0].entries.find((one) => one.id === 'cmd'))
  })

  it('leaves a menu with no Dashboards entry as it is', () => {
    expect(withDashboardChildren(CORE_MENU, dashboardChildren([ORDERS], true))).toBe(CORE_MENU)
  })

  it('makes a dashboard’s page its sub-entry, and the entry’s name go to the first dashboard', () => {
    const menu = withDashboardChildren(menuWithDashboards(CORE_MENU), dashboardChildren([ORDERS, SPEND], true))
    expect(activeMenuIds(menu, '/dashboards/d-spend')).toEqual({ entryId: 'dashboards', childId: 'dashboards/d-spend' })
    expect(activeMenuIds(menu, '/dashboards/new')).toEqual({ entryId: 'dashboards', childId: 'dashboards/new' })
    expect(activeMenuIds(menu, '/dashboards/components')).toEqual({ entryId: 'dashboards', childId: null })
    const entry = menu.sections[0].entries.find((one) => one.id === 'dashboards')
    if (entry === undefined) throw new Error('no Dashboards entry')
    const view = navEntryView(entry, activeMenuIds(menu, '/dashboards/d-spend'), NO_CHOICES)
    expect(view.href).toBe('/dashboards/d-orders')
    expect(view.open).toBe(true)
    expect(view.holdsPage).toBe(true)
    expect(view.subEntries.filter((sub) => sub.isPage).map((sub) => sub.child.href)).toEqual(['/dashboards/d-spend'])
  })

  it('appends Alerts sub-entry with live firing count for managers when alerts are enabled', () => {
    const withZero = dashboardChildren([ORDERS], true, { alertsEnabled: true, firingAlertCount: 0 })
    expect(withZero.map((c) => [c.id, c.label, c.href])).toEqual([
      ['dashboards/d-orders', 'Orders this week', '/dashboards/d-orders'],
      ['dashboards/new', NEW_DASHBOARD, '/dashboards/new'],
      ['dashboards/alerts', 'Alerts', '/dashboards/alerts'],
    ])
    const withFiring = dashboardChildren([ORDERS], true, { alertsEnabled: true, firingAlertCount: 3 })
    expect(withFiring[2].label).toBe('Alerts (3)')
    expect(dashboardChildren([ORDERS], false, { alertsEnabled: true, firingAlertCount: 3 }).map((c) => c.id)).toEqual([
      'dashboards/d-orders',
    ])
    expect(dashboardChildren([], true, { alertsEnabled: true, firingAlertCount: 2 })).toBe(NO_DASHBOARD_CHILDREN)
    const menu = withDashboardChildren(menuWithDashboards(CORE_MENU), withFiring)
    expect(activeMenuIds(menu, '/dashboards/alerts')).toEqual({ entryId: 'dashboards', childId: 'dashboards/alerts' })
  })
})
