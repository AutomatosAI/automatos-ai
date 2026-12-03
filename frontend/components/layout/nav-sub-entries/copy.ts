/** PRD-291 §4.10 — the words the menus' sub-entry pieces say. */

/** Read after an entry's name when one of its sub-entries is the page (the entry has no fill). */
export const CURRENT_SECTION_NOTE = 'current section'

/** The chevron's name: what pressing it does. */
export function groupToggleName(label: string, open: boolean): string {
  return `${open ? 'Hide' : 'Show'} ${label} pages`
}

/** A rail icon's name: the entry's label, and the note when it holds the page. */
export function railEntryName(label: string, holdsPage: boolean): string {
  return holdsPage ? `${label}, ${CURRENT_SECTION_NOTE}` : label
}
