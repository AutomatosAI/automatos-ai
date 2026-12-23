/** PRD-291 §4.10 — the words the menus' sub-entry pieces say. */
import { QUESTIONS_COUNT_ID, SUMMARY_COUNT_ID, WATCHLIST_COUNT_ID } from './counts'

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

/** PRD-292 §4.4 — what each counted sub-entry's number is, said after it ("16 waiting"). */
const COUNT_WORDS: Readonly<Record<string, string>> = {
  [SUMMARY_COUNT_ID]: 'waiting',
  [QUESTIONS_COUNT_ID]: 'open',
  [WATCHLIST_COUNT_ID]: 'live',
}

/** The count in words ("16 waiting"). A sub-entry with no words of its own says the number alone. */
export function subEntryCountNote(childId: string, count: number): string {
  const word = Object.prototype.hasOwnProperty.call(COUNT_WORDS, childId) ? COUNT_WORDS[childId] : null
  return word === null ? `${count}` : `${count} ${word}`
}

/**
 * A sub-entry link's name when it carries a count: its label, then the count in words ("Summary,
 * 16 waiting"). Undefined without a count, so the link is named by its label as before.
 */
export function subEntryLinkName(label: string, childId: string, count: number): string | undefined {
  return count > 0 ? `${label}, ${subEntryCountNote(childId, count)}` : undefined
}
