/**
 * PRD-288 §9.4 — the classic rail's and the classic phone menu's own look for core's entries.
 *
 * Both menus draw the served menu's entries (lib/menu), but keep the icon and colour each entry
 * has always had there: one map, keyed by the served entry id, shared by sidebar.tsx and
 * mobile-sidebar.tsx. An id it does not know (a module's entry) takes the served icon
 * (lib/menu/icons.ts) and no colour of its own, so it draws in the menus' default colour.
 *
 * The colour classes live here, under components/, so Tailwind's content scan sees them.
 */
import type { LucideIcon } from 'lucide-react'
import {
  BarChart3,
  Bot,
  Building2,
  ClipboardList,
  Database,
  GitPullRequest,
  MessageCircle,
  Package,
  Radar,
  Store,
  Users,
  Wrench,
} from 'lucide-react'

import { menuIcon } from '@/lib/menu/icons'
import type { MenuDocument, MenuEntry } from '@/lib/menu/types'

export interface ClassicNavLook {
  readonly icon: LucideIcon
  /** The icon's colour class; undefined draws the menu's default colour. */
  readonly iconColor?: string
}

const CLASSIC_NAV_LOOKS: Readonly<Record<string, ClassicNavLook>> = Object.freeze({
  chat: { icon: MessageCircle, iconColor: 'text-primary' },
  cmd: { icon: Radar, iconColor: 'text-[hsl(var(--info))]' },
  assign: { icon: ClipboardList, iconColor: 'text-[hsl(var(--chart-4))]' },
  deliv: { icon: Package, iconColor: 'text-[hsl(var(--chart-3))]' },
  pdlc: { icon: GitPullRequest, iconColor: 'text-primary' },
  agents: { icon: Bot, iconColor: 'text-primary' },
  tools: { icon: Wrench, iconColor: 'text-[hsl(var(--warning))]' },
  kb: { icon: Database, iconColor: 'text-[hsl(var(--success))]' },
  market: { icon: Store, iconColor: 'text-primary' },
  team: { icon: Users, iconColor: 'text-[hsl(var(--info))]' },
  analytics: { icon: BarChart3, iconColor: 'text-cyan-400' },
  admin: { icon: Building2, iconColor: 'text-[hsl(var(--warning))]' },
})

/** The classic menus' icon and colour for `entry`: its own for a core entry, the served icon otherwise. */
export function classicNavLook(entry: MenuEntry): ClassicNavLook {
  return Object.prototype.hasOwnProperty.call(CLASSIC_NAV_LOOKS, entry.id)
    ? CLASSIC_NAV_LOOKS[entry.id]
    : { icon: menuIcon(entry.icon) }
}

/**
 * The served sections' entries, in the served order (the classic menus draw no group headings).
 * Each keeps its sub-entries in `children` (PRD-291 §4.10), which the menus draw under it
 * (nav-sub-entries/); the list itself stays one level.
 */
export function classicNavEntries(menu: MenuDocument | null): readonly MenuEntry[] {
  return menu === null ? [] : menu.sections.flatMap((section) => section.entries)
}
