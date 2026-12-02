/**
 * PRD-288 §9.4 — which menu entry a path belongs to, from the served `match` prefixes. The one
 * resolver Studio's sidebar, the classic rail, the classic phone menu and the theme SDK's
 * `resolveActiveNavId` all use.
 *
 * An entry is active on a path equal to one of its prefixes, or under it at a path-segment
 * boundary (`/team` covers `/team/x`, never `/teams`). A prefix that itself ends in `/` matches by
 * plain prefix (`/missions/` covers `/missions/7`, not `/missions`). When several entries match,
 * the longest prefix wins; the footer's entries (Settings) count too.
 */
import type { MenuDocument, MenuEntry } from './types'

const NO_MATCH = -1

/** How long a match `prefix` makes for `pathname`, or NO_MATCH. */
function matchLength(pathname: string, prefix: string): number {
  if (prefix.endsWith('/')) return pathname.startsWith(prefix) ? prefix.length : NO_MATCH
  return pathname === prefix || pathname.startsWith(`${prefix}/`) ? prefix.length : NO_MATCH
}

function bestMatch(entry: MenuEntry, pathname: string): number {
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
