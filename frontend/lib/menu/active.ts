/**
 * PRD-288 §9.4 — which menu entry a path belongs to, from the served `match` prefixes. The one
 * resolver Studio's sidebar, the classic rail, the classic phone menu and the theme SDK's
 * `resolveActiveNavId` all use.
 *
 * An entry is active on a path equal to one of its prefixes, or under it at a path-segment
 * boundary (`/team` covers `/team/x`, never `/teams`). A prefix that itself ends in `/` matches by
 * plain prefix (`/missions/` covers `/missions/7`, not `/missions`). When several entries match,
 * the longest prefix wins; the footer's entries (Settings) count too.
 *
 * PRD-291 §4.10: within the active entry, the sub-entry is found by the same rule over its
 * sub-entries' prefixes (`resolveActiveChildId`, `activeMenuIds`). The entry is drawn as holding
 * the active page; the sub-entry is the active page.
 */
import type { MenuDocument, MenuEntry } from './types'

const NO_MATCH = -1

/** How long a match `prefix` makes for `pathname`, or NO_MATCH. */
function matchLength(pathname: string, prefix: string): number {
  if (prefix.endsWith('/')) return pathname.startsWith(prefix) ? prefix.length : NO_MATCH
  return pathname === prefix || pathname.startsWith(`${prefix}/`) ? prefix.length : NO_MATCH
}

/**
 * Whether `pathname` is on `prefix` or under it, by the entries' rule. PRD-293 §4.4: the classic
 * rail's and phone menu's own Settings link is active on `/settings` and every section under it.
 */
export function isOnPrefix(pathname: string | null, prefix: string): boolean {
  return pathname !== null && matchLength(pathname, prefix) !== NO_MATCH
}

/** Anything matched by served prefixes: an entry or a sub-entry. */
interface Matched {
  readonly id: string
  readonly match: readonly string[]
}

function bestMatch(entry: Matched, pathname: string): number {
  return entry.match.reduce((best, prefix) => Math.max(best, matchLength(pathname, prefix)), NO_MATCH)
}

/** Every entry of the menu, sections in order and then the footer. */
export function menuEntries(menu: MenuDocument): readonly MenuEntry[] {
  return [...menu.sections.flatMap((section) => section.entries), ...menu.footer]
}

/** The id of the entry `pathname` belongs to, or null. */
export function resolveActiveEntryId(menu: MenuDocument, pathname: string): string | null {
  const winner = menuEntries(menu).reduce<{ readonly id: string | null; readonly length: number }>(
    (best, entry) => {
      const length = bestMatch(entry, pathname)
      return length > best.length ? { id: entry.id, length } : best
    },
    { id: null, length: NO_MATCH },
  )
  return winner.id
}

/** The sub-entry of `children` whose prefix is the longest match for `pathname`, by the entries' rule, or null. */
function longestMatchId(children: readonly Matched[], pathname: string): string | null {
  const winner = children.reduce<{ readonly id: string | null; readonly length: number }>(
    (best, child) => {
      const length = bestMatch(child, pathname)
      return length > best.length ? { id: child.id, length } : best
    },
    { id: null, length: NO_MATCH },
  )
  return winner.id
}

function entryById(menu: MenuDocument, id: string): MenuEntry | undefined {
  return menuEntries(menu).find((entry) => entry.id === id)
}

/**
 * PRD-291 §4.10 — the id of the sub-entry `pathname` belongs to, within the active entry: the one
 * whose `match` is the longest prefix of the path. Null when the active entry has no sub-entries,
 * or none of them matches. `/agents`, `/agents/new` and `/agents/12` give `agents/roster`.
 */
export function resolveActiveChildId(menu: MenuDocument, pathname: string): string | null {
  return activeMenuIds(menu, pathname).childId
}

/** The active entry and, within it, the active sub-entry, for a sidebar to mark both at once. */
export interface ActiveMenuIds {
  readonly entryId: string | null
  readonly childId: string | null
}

/** Both ids for `pathname`: the entry holding the page and the sub-entry that is the page. */
export function activeMenuIds(menu: MenuDocument, pathname: string): ActiveMenuIds {
  const entryId = resolveActiveEntryId(menu, pathname)
  const children = entryId === null ? undefined : entryById(menu, entryId)?.children
  const childId = children === undefined ? null : longestMatchId(children, pathname)
  return { entryId, childId }
}
