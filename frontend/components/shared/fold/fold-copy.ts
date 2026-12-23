/**
 * PRD-293 §4.5 to §4.9, PRD-315 — the words of a card that opens and closes, on every page that has one: the marks
 * it carries, the buttons above a page's cards, and the line under a list that shows its first rows.
 */

/** The marks a row or a card carries. */
export const CHANGED = 'Changed'
export const UNSAVED = 'Unsaved'
export const RESET = 'Reset'

/** The Reset link's name for a screen reader: which row it resets. */
export function resetLabel(label: string): string {
  return `Reset ${label}`
}

/** Above a page's cards. */
export const OPEN_ALL = 'Open all'
export const CLOSE_ALL = 'Close all'

/** Under a list that shows its first rows. */
export const SHOW_MORE = 'Show more'
export function shownOf(shown: number, total: number): string {
  return `${shown} of ${total} shown`
}

/** The mark on an operator's card (PRD-293 §4.9). */
export const FOR_THE_WHOLE_INSTALL = 'For the whole install'
