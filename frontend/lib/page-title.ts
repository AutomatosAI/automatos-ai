/**
 * PRD-315 8.1 — what a browser tab says: the page's own name, then the product's ("Tools & Integrations ·
 * Automatos"). A page's name is the menu's (lib/menu/pages.ts) or, in Settings, its section's; the pages with no row
 * in either are named here. Who applies it: components/layout/page-title.tsx.
 */
import { REVIEW_QUEUES } from '@/lib/admin/review-queues'
import { MARKETPLACE_TITLE, SITE_NAME } from '@/lib/marketplace/share-card'
import { isOnPrefix } from '@/lib/menu/active'
import { menuPageName } from '@/lib/menu/pages'
import type { MenuDocument } from '@/lib/menu/types'
import { SETTINGS_HREF, isSettingsSectionId, settingsSection } from '@/lib/settings/sections'
import type { ThemeNavItem } from '@/lib/theme-host/registry-types'

/** What the server titles a page that has no title of its own (app/layout.tsx). */
export const APP_TITLE = 'Automatos AI Platform'

/** The titles the server gives many pages alike. Any other title is the page's own (a 404, an item's share card). */
const SHARED_TITLES: readonly string[] = [APP_TITLE, MARKETPLACE_TITLE]

export function isSharedTitle(title: string): boolean {
  return SHARED_TITLES.includes(title)
}

/** "<name> · Automatos". Spaces are folded, as the browser folds them when it reads a title back. */
export function tabTitle(name: string): string {
  return `${name.replace(/\s+/g, ' ').trim()} · ${SITE_NAME}`
}

/** The pages with no row in the menu or in Settings, by address, each under its own heading. */
const NAMED_HERE: ReadonlyMap<string, string> = new Map([
  ['/agents/new', 'New agent'],
  ['/dashboards/new', 'New dashboard'],
  ['/dashboards/components', 'Dashboard components'],
  ...REVIEW_QUEUES.map((queue): [string, string] => [queue.href, queue.label]),
  ['/admin/plugins/upload', 'Plugin Upload'],
  ['/marketplace/publish', 'Publish Widget'],
  ['/marketplace/widgets', 'Widget Marketplace'],
  ['/marketplace/developer', 'Developer Dashboard'],
])

const UNDER_SETTINGS = `${SETTINGS_HREF}/`

function settingsName(pathname: string): string | null {
  if (!pathname.startsWith(UNDER_SETTINGS)) return null
  const segment = pathname.slice(UNDER_SETTINGS.length)
  return isSettingsSectionId(segment) ? settingsSection(segment).label : null
}

const HOME = '/'

/** A theme's own page, by the name its menu gives it; of two on the path, the longer address. */
function themePageName(pathname: string, nav: readonly ThemeNavItem[]): string | null {
  const on = nav.filter((item) => (item.path === HOME ? pathname === HOME : isOnPrefix(pathname, item.path)))
  return [...on].sort((a, b) => b.path.length - a.path.length)[0]?.label ?? null
}

export interface PagePlace {
  readonly pathname: string
  /** The address's `?tab=`. */
  readonly tab: string | null
  /** The served menu; null while none is loaded. */
  readonly menu: MenuDocument | null
  /** The active theme's own pages. */
  readonly themeNav: readonly ThemeNavItem[]
}

/** The name of the page at `place`, or null when nothing names it. */
export function pageName({ pathname, tab, menu, themeNav }: PagePlace): string | null {
  return (
    NAMED_HERE.get(pathname) ??
    settingsName(pathname) ??
    (menu === null ? null : menuPageName(menu, pathname, tab)) ??
    themePageName(pathname, themeNav)
  )
}
