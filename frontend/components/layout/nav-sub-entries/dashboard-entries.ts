/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — each saved dashboard is a sub-entry under Dashboards
 * in the side menu, then "New dashboard" for a manager, as plain data. Core serves the Dashboards entry without
 * sub-entries (the menu is the same for everyone in a role); the browser adds them from the list this person may open
 * (`GET /api/dashboards`), so Studio's sidebar, the classic rail and the classic phone menu all draw them through the
 * one sub-entry mechanism (./model.ts).
 *
 * With no dashboard saved there are no sub-entries: the entry then goes to the Dashboards page, where the starting
 * point and "Describe a new dashboard" are (an entry's name goes to its first sub-entry, which would skip them).
 */
import type { MenuChild, MenuDocument, MenuEntry, MenuSection } from '@/lib/menu/types'
import type { DashboardListItem } from '@/lib/dashboards/types'
import { NEW_DASHBOARD, dashboardAlertsLabel } from '@/lib/dashboards/labels-at-rest'

import { DASHBOARD_ALERTS_HREF, NEW_DASHBOARD_HREF, dashboardHref } from '@/components/dashboards/page/hrefs'

/** The id core serves the Dashboards entry with (orchestrator/services/core_menu/entries.py). */
export const DASHBOARDS_ENTRY_ID = 'dashboards'
export const NEW_DASHBOARD_CHILD_ID = `${DASHBOARDS_ENTRY_ID}/new`
export const ALERTS_CHILD_ID = `${DASHBOARDS_ENTRY_ID}/alerts`

export const NO_DASHBOARD_CHILDREN: readonly MenuChild[] = Object.freeze([])

export interface DashboardChildrenOptions {
  readonly alertsEnabled?: boolean
  readonly firingAlertCount?: number
}

function child(id: string, label: string, href: string): MenuChild {
  return { id, label, href, match: [href] }
}

/** The sub-entries for `items`, in the list's order, then "New dashboard" (and "Alerts" when available) for a manager. */
export function dashboardChildren(
  items: readonly DashboardListItem[],
  canMake: boolean,
  options?: DashboardChildrenOptions,
): readonly MenuChild[] {
  if (items.length === 0) return NO_DASHBOARD_CHILDREN
  const saved = items.map((item) => child(`${DASHBOARDS_ENTRY_ID}/${item.id}`, item.title, dashboardHref(item.id)))
  if (!canMake) return saved
  const out = [...saved, child(NEW_DASHBOARD_CHILD_ID, NEW_DASHBOARD, NEW_DASHBOARD_HREF)]
  if (options?.alertsEnabled) {
    out.push(child(ALERTS_CHILD_ID, dashboardAlertsLabel(options.firingAlertCount ?? 0), DASHBOARD_ALERTS_HREF))
  }
  return out
}

function withChildren(entry: MenuEntry, children: readonly MenuChild[]): MenuEntry {
  return entry.id === DASHBOARDS_ENTRY_ID ? { ...entry, children } : entry
}

function sectionWith(section: MenuSection, children: readonly MenuChild[]): MenuSection {
  return { ...section, entries: section.entries.map((entry) => withChildren(entry, children)) }
}

/** `menu` with the Dashboards entry given `children`; the same menu when there are none or no such entry. */
export function withDashboardChildren(menu: MenuDocument, children: readonly MenuChild[]): MenuDocument {
  if (children.length === 0) return menu
  const holds = menu.sections.some((section) => section.entries.some((entry) => entry.id === DASHBOARDS_ENTRY_ID))
  if (!holds) return menu
  return { ...menu, sections: menu.sections.map((section) => sectionWith(section, children)) }
}
