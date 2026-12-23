/**
 * PRD-293 §4.5 to §4.7, §4.9, D24, D32 — the words the shared Settings parts own. A section passes its own
 * words (labels, help, summaries, what a reset changes); these are the ones every section shares.
 */

/** The marks a row or a card carries. */
export const CHANGED = 'Changed'
export const UNSAVED = 'Unsaved'
export const RESET = 'Reset'

/** The Reset link's name for a screen reader: which row it resets. */
export function resetLabel(label: string): string {
  return `Reset ${label}`
}

/** Above a section's cards. */
export const OPEN_ALL = 'Open all'
export const CLOSE_ALL = 'Close all'

/** Under a list that shows its first rows. */
export const SHOW_MORE = 'Show more'
export function shownOf(shown: number, total: number): string {
  return `${shown} of ${total} shown`
}

/** Where a value comes from (§4.6): one chip per row. */
export type ValueSource = 'default' | 'set_here' | 'environment'

export const SOURCE_WORDS: Readonly<Record<ValueSource, string>> = {
  default: 'Default',
  set_here: 'Set here',
  environment: 'Set by the environment',
}

/** Why a row is locked: the three sentences in use (§4.5, D24). A section passes one of these, or its own. */
export const LOCKED_BY_OPERATOR = 'Switched off for this install by the operator.'
export const NOT_SUPPORTED_BY_MODEL = 'This model does not support it.'
export const LOCKED_BY_ENVIRONMENT = 'Set by the environment. Locked for this install.'

/** A read-only row with nothing in it. */
export const NOT_SET = 'Not set'

/** A switch's state, written beside it. */
export const ON = 'On'
export const OFF = 'Off'

/** A save made at once: the brief word beside the control, and the line when the server answered no sentence. */
export const SAVED = 'Saved'
export const NOT_SAVED_FALLBACK = 'Not saved. Try again in a moment.'

/** A secret (§4.7, D32). */
export const SECRET_SET = 'Set'
export const SECRET_NOT_SET = 'Not set'
export const REPLACE = 'Replace'
export const REMOVE = 'Remove'
export const SAVE_KEY = 'Save key'
export const CANCEL = 'Cancel'
export const NEW_VALUE_PLACEHOLDER = 'Paste the new value'
export const OLD_KEY_STAYS = 'The saved key stays in use until you save.'
export const REMOVE_SECRET_BODY = 'Anything that uses it stops working until a new one is saved.'

export function newValueLabel(label: string): string {
  return `New value for ${label}`
}

export function removeSecretTitle(label: string): string {
  return `Remove ${label}?`
}

/** The language a date is written in. */
const DATE_LOCALE = 'en-GB'
const DATE_FORMAT: Intl.DateTimeFormatOptions = { day: 'numeric', month: 'long', year: 'numeric' }

/** "12 October 2026", or null when the moment cannot be read. */
function dayOf(at: string): string | null {
  const moment = new Date(at)
  return Number.isNaN(moment.getTime()) ? null : new Intl.DateTimeFormat(DATE_LOCALE, DATE_FORMAT).format(moment)
}

/** When a secret was set and by whom, from what the caller has: "12 October 2026 by Mara Ilves", or less, or null. */
export function setWhenLine(at: string | null | undefined, by: string | null | undefined): string | null {
  const day = at ? dayOf(at) : null
  const who = by?.trim() || null
  if (day && who) return `${day} by ${who}`
  if (day) return day
  return who ? `By ${who}` : null
}

/** The mark on an operator's card (§4.9). */
export const FOR_THE_WHOLE_INSTALL = 'For the whole install'
