/**
 * PRD-261 A-10a, PRD-288 §9.4 — the core nav items a theme's frame may draw: the menu core
 * serves (lib/menu), which core has already cut to this caller's edition, role and plan. Pure
 * data, no React and no icons: a theme draws its own. Each item's group is its section's label,
 * so a module's section reaches a theme as one more group. The routes stay in the served menu,
 * never a second list here. Since SDK 1.8.0 an item may carry its sub-entries (`children`).
 */
import type { MenuChild, MenuDocument, MenuEntry } from '@/lib/menu/types'

/**
 * SDK 1.8.0 (PRD-291 §4.10) — one sub-entry of a core nav item. It carries no `match`: a theme
 * asks `resolveActiveNavChildId(pathname)` which one is active.
 */
export interface CoreNavChild {
  readonly id: string
  readonly label: string
  /** A path inside the app. */
  readonly href: string
}

export interface CoreNavItem {
  readonly id: string
  readonly label: string
  /** One line about the page; null when the menu has none. */
  readonly description: string | null
  readonly href: string
  /** The menu group: its section's label ('OPERATIONS', or a module's); null for the footer. */
  readonly group: string | null
  /** Opens in a new tab (Docs). */
  readonly external: boolean
  /**
   * SDK 1.8.0: the item's sub-entries, in order; absent when it has none. A frame built for 1.8.0
   * or later draws them under the item and marks the one `resolveActiveNavChildId` names.
   */
  readonly children?: readonly CoreNavChild[]
}

export interface CoreNav {
  /** The menu's items in the menu's own order, groups included. */
  readonly primary: readonly CoreNavItem[]
  /** Docs and Settings, where Studio shows them at the foot of its sidebar. */
  readonly footer: readonly CoreNavItem[]
}

/** The core nav before any menu is known: nothing to draw yet. */
export const EMPTY_CORE_NAV: CoreNav = Object.freeze({ primary: Object.freeze([]), footer: Object.freeze([]) })

function toCoreChild(child: MenuChild): CoreNavChild {
  return Object.freeze({ id: child.id, label: child.label, href: child.href })
}

function toCoreItem(entry: MenuEntry, group: string | null): CoreNavItem {
  const item: CoreNavItem = {
    id: entry.id,
    label: entry.label,
    description: entry.description,
    href: entry.href,
    group,
    external: entry.external,
  }
  if (entry.children === undefined) return Object.freeze(item)
  return Object.freeze({ ...item, children: Object.freeze(entry.children.map(toCoreChild)) })
}

/** The core nav for a served menu, frozen. */
export function buildCoreNav(menu: MenuDocument): CoreNav {
  const primary = menu.sections.flatMap((section) => section.entries.map((entry) => toCoreItem(entry, section.label)))
  const footer = menu.footer.map((entry) => toCoreItem(entry, null))
  return Object.freeze({ primary: Object.freeze(primary), footer: Object.freeze(footer) })
}
