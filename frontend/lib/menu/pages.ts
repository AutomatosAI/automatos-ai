/**
 * PRD-315 8.1, 8.2 — every page the served menu leads to, under the name the menu gives it: the list ⌘K searches,
 * and the name a page's browser tab says. The labels are the server's, so a page renamed in the menu is renamed in
 * both, and a page the person is not served is never listed.
 *
 * An entry comes first, then its sub-entries, then the few pages inside it that are a tab or an address of their
 * own and have no row in the menu.
 */
import { activeMenuIds, menuEntries } from './active'
import type { MenuDocument, MenuEntry } from './types'

export interface MenuPage {
  readonly id: string
  readonly label: string
  readonly href: string
  /** Opens in a new tab (Docs). */
  readonly external: boolean
  /** The label of the entry the page is under, or a module's name for its entries; null for core's own entries. */
  readonly under: string | null
  /** The entry's shorter name; null for a page under it. */
  readonly shortLabel: string | null
}

export interface PageOffTheMenu {
  readonly id: string
  /** The menu entry it belongs to: listed only while that entry is served. */
  readonly entry: string
  readonly label: string
  readonly href: string
}

/** The pages inside an entry's page that the menu has no row for. */
const PAGES_OFF_THE_MENU: readonly PageOffTheMenu[] = [
  { id: 'assign/playbooks', entry: 'assign', label: 'Playbooks', href: '/assignments?tab=playbooks' },
  { id: 'assign/missions', entry: 'assign', label: 'Missions', href: '/assignments?tab=missions' },
  { id: 'deliv/blogs', entry: 'deliv', label: 'Blogs', href: '/deliverables?tab=blogs' },
  { id: 'deliv/templates', entry: 'deliv', label: 'Templates', href: '/deliverables?tab=templates' },
  { id: 'deliv/explorer', entry: 'deliv', label: 'Explorer', href: '/deliverables/explorer' },
]

/** One more, there only while the platform offers Socials (PRD-251 D1), which the menu does not say: ⌘K adds it. */
export const SOCIALS_PAGE: PageOffTheMenu = { id: 'socials', entry: 'deliv', label: 'Socials', href: '/deliverables?tab=socials' }

/** The query parameter a page's tab is named by. */
export const PAGE_TAB_PARAM = 'tab'

function pagesOfEntry(entry: MenuEntry, moduleName: string | null = null): readonly MenuPage[] {
  const itself: MenuPage = {
    id: entry.id,
    label: entry.label,
    href: entry.href,
    external: entry.external,
    under: moduleName === entry.label ? null : moduleName,
    shortLabel: entry.short_label,
  }
  const inside = [...(entry.children ?? []), ...PAGES_OFF_THE_MENU.filter((page) => page.entry === entry.id)]
  return [itself, ...inside.map(({ id, label, href }) => ({ id, label, href, external: false, under: entry.label, shortLabel: null }))]
}

/** Every page `menu` leads to, in its order; none while no menu is loaded. */
export function menuPages(menu: MenuDocument | null): readonly MenuPage[] {
  if (menu === null) return []
  return [
    ...menu.sections.flatMap((section) => section.entries.flatMap((entry) => pagesOfEntry(entry, section.module?.name))),
    ...menu.footer.flatMap((entry) => pagesOfEntry(entry)),
  ]
}

const wordsOf = (text: string): readonly string[] => text.toLowerCase().split(/\s+/).filter(Boolean)

/** Whether each word of the query starts a word of the page's name, its shorter name or its entry's name. */
function isNamedBy(page: MenuPage, query: string): boolean {
  const names = [page.label, page.shortLabel, page.under].flatMap((name) => (name === null ? [] : wordsOf(name)))
  return wordsOf(query).every((word) => names.some((name) => name.startsWith(word)))
}

/** The pages `query` finds: those whose name holds it, then those found by another name; all of them for no query. */
export function searchMenuPages(pages: readonly MenuPage[], query: string): readonly MenuPage[] {
  const wanted = query.trim().toLowerCase()
  if (!wanted) return pages
  const holds = (page: MenuPage) => page.label.toLowerCase().includes(wanted)
  return [...pages.filter(holds), ...pages.filter((page) => !holds(page) && isNamedBy(page, wanted))]
}

/** Whether `href` is the page at `pathname` with that `?tab=`. */
function isAt(href: string, pathname: string, tab: string | null): boolean {
  const [path, query = ''] = href.split('?')
  return path === pathname && new URLSearchParams(query).get(PAGE_TAB_PARAM) === (query ? tab : null)
}

/**
 * The name of the page at `pathname`, as the menu has it: a tab or page of its own inside an entry, else the
 * sub-entry the path belongs to, else the entry. Null for an address the menu does not cover.
 */
export function menuPageName(menu: MenuDocument, pathname: string, tab: string | null): string | null {
  const inside = [...PAGES_OFF_THE_MENU, SOCIALS_PAGE].find((page) => isAt(page.href, pathname, tab))
  if (inside) return inside.label
  const { entryId, childId } = activeMenuIds(menu, pathname)
  const entry = menuEntries(menu).find((candidate) => candidate.id === entryId)
  const child = entry?.children?.find((candidate) => candidate.id === childId)
  return child?.label ?? entry?.label ?? null
}
