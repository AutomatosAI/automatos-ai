/**
 * PRD-291 §4.10 — what a menu draws for an entry and its sub-entries, as plain data.
 *
 * Studio's sidebar, the classic rail and the classic phone menu all draw from this: which entry is
 * the page (the fill), which entry holds the page (one of its sub-entries is the page: marked, no
 * fill), which sub-entry is the page, whether a group is open, and where its name goes. The active
 * ids come only from `activeMenuIds(menu, pathname)` (lib/menu/active.ts).
 *
 * A group opens by itself on one of its pages; the person can still open or close it, and that
 * choice holds while they move between that entry's own pages (close Agent Management on the
 * Roster, open an agent, and it stays closed). Only when the address moves to another entry's pages
 * does the entry now holding the page drop the person's choice, so a group opens by itself again
 * when the person comes back to it from somewhere else. Opening one group never closes another.
 */
import type { ActiveMenuIds } from '@/lib/menu/active'
import type { MenuChild, MenuEntry } from '@/lib/menu/types'

/** The person's own open or closed choices, by entry id. An entry not named follows the address. */
export type OpenChoices = Readonly<Record<string, boolean>>

export const NO_CHOICES: OpenChoices = Object.freeze({})

/** The ids before a menu or an address is known: nothing is active. */
export const NO_ACTIVE_IDS: ActiveMenuIds = Object.freeze({ entryId: null, childId: null })

export interface SubEntryView {
  readonly child: MenuChild
  /** This sub-entry is the page: the fill and `aria-current="page"`. */
  readonly isPage: boolean
}

export interface NavEntryView {
  readonly entry: MenuEntry
  /** The entry itself is the page: the fill and `aria-current="page"`. */
  readonly isPage: boolean
  /** One of its sub-entries is the page: marked for eye and ear, with no fill. */
  readonly holdsPage: boolean
  readonly hasSubEntries: boolean
  /** Its sub-entries are shown (always false for an entry without any). */
  readonly open: boolean
  /** Where its name goes: its first sub-entry's address, or its own when it has none. */
  readonly href: string
  readonly subEntries: readonly SubEntryView[]
}

function subEntriesOf(entry: MenuEntry): readonly MenuChild[] {
  return entry.children ?? []
}

/** What to draw for `entry`, given the active ids and the person's choices. */
export function navEntryView(entry: MenuEntry, ids: ActiveMenuIds, choices: OpenChoices): NavEntryView {
  const children = subEntriesOf(entry)
  const hasSubEntries = children.length > 0
  const isActiveEntry = entry.id === ids.entryId
  const chosen = Object.prototype.hasOwnProperty.call(choices, entry.id) ? choices[entry.id] : undefined
  return {
    entry,
    isPage: isActiveEntry && ids.childId === null,
    holdsPage: isActiveEntry && ids.childId !== null,
    hasSubEntries,
    open: hasSubEntries && (chosen ?? isActiveEntry),
    href: hasSubEntries ? children[0].href : entry.href,
    subEntries: children.map((child) => ({ child, isPage: child.id === ids.childId })),
  }
}

/** `navEntryView` for each of `entries`, in order. */
export function navEntryViews(
  entries: readonly MenuEntry[],
  ids: ActiveMenuIds,
  choices: OpenChoices,
): readonly NavEntryView[] {
  return entries.map((entry) => navEntryView(entry, ids, choices))
}

/** `choices` with the person's choice for `entryId` set to `open`. */
export function withChoice(choices: OpenChoices, entryId: string, open: boolean): OpenChoices {
  return { ...choices, [entryId]: open }
}

/**
 * `choices` after the active entry changed (the address moved to another entry's pages): the entry
 * now holding the page (if any) follows the address again, so it opens by itself; every other
 * choice is kept. A move within one entry's pages does not call this, so the choice holds there.
 */
export function choicesOnEntryChange(choices: OpenChoices, activeEntryId: string | null): OpenChoices {
  if (activeEntryId === null || !Object.prototype.hasOwnProperty.call(choices, activeEntryId)) return choices
  return Object.fromEntries(Object.entries(choices).filter(([id]) => id !== activeEntryId))
}
