/**
 * PRD-261 A-10a, PRD-288 §9.4 — the core nav items a theme's frame may draw: the menu core
 * serves (lib/menu), which core has already cut to this caller's edition, role and plan. Pure
 * data, no React and no icons: a theme draws its own. Each item's group is its section's label,
 * so a module's section reaches a theme as one more group. The routes stay in the served menu,
 * never a second list here.
 */
import type { MenuDocument, MenuEntry } from '@/lib/menu/types'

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
}

export interface CoreNav {
  /** The menu's items in the menu's own order, groups included. */
  readonly primary: readonly CoreNavItem[]
  /** Docs and Settings, where Studio shows them at the foot of its sidebar. */
  readonly footer: readonly CoreNavItem[]
}

/** The core nav before any menu is known: nothing to draw yet. */
export const EMPTY_CORE_NAV: CoreNav = Object.freeze({ primary: Object.freeze([]), footer: Object.freeze([]) })

function toCoreItem(entry: MenuEntry, group: string | null): CoreNavItem {
  return Object.freeze({
    id: entry.id,
    label: entry.label,
    description: entry.description,
    href: entry.href,
    group,
    external: entry.external,
  })
}

/** The core nav for a served menu, frozen. */
export function buildCoreNav(menu: MenuDocument): CoreNav {
  const primary = menu.sections.flatMap((section) => section.entries.map((entry) => toCoreItem(entry, section.label)))
  const footer = menu.footer.map((entry) => toCoreItem(entry, null))
  return Object.freeze({ primary: Object.freeze(primary), footer: Object.freeze(footer) })
}
