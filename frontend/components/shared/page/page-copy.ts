/**
 * PRD-293 US-401 — the words every page built on the shared page parts says the same way: Save and the Save
 * bar, the leave question, the read-only line, a value nobody set, loading and a failed load. A page keeps its
 * own words (its tab names, its states) in its own copy file.
 */

// Save and the Save bar
export const SAVE = 'Save'
export const SAVING = 'Saving…'
export const SAVED = 'Saved'
export const DISCARD = 'Discard'
export const UNSAVED_CHANGES = 'Unsaved changes'
export const EVERYTHING_ELSE_SAVED = 'Everything else was saved.'

// The leave question
export const LEAVE_TITLE = 'Leave with unsaved changes?'
export const STAY = 'Stay'
/** The name in the question when the thing being edited has none yet. */
export const THIS_PAGE = 'This page'

// Read-only, values, loading and a failed load
export const READ_ONLY = 'You have read-only access.'
/** An empty value, as a viewer reads it. */
export const NOT_SET = '—'
export const RETRY = 'Retry'
export const NOTHING_CHANGED = 'Nothing was changed.'

/** "A", "A and B", "A, B and C". */
export function joinWords(words: readonly string[]): string {
  if (words.length <= 1) return words.join('')
  return `${words.slice(0, -1).join(', ')} and ${words[words.length - 1]}`
}

/** Where the unsaved changes are, for the Save bar: "on General and Model"; '' when no area is named. */
export function unsavedOn(labels: readonly string[]): string {
  return labels.length ? `on ${joinWords(labels)}` : ''
}

/** "<name> has unsaved changes on A and B. Save them before you leave?" */
export function unsavedQuestion(name: string, labels: readonly string[]): string {
  const where = labels.length ? ` on ${joinWords(labels)}` : ''
  return `${name} has unsaved changes${where}. Save them before you leave?`
}

/** "Loading <name>…": what a loading page or section says while its read is on the way. */
export function loadingWords(name: string): string {
  return `Loading ${name}…`
}

/** "<name> did not load": the heading of a failed load. */
export function didNotLoad(name: string): string {
  return `${name} did not load`
}

export interface PartFailure {
  readonly label: string
  /** The server's own sentence when it refused the change (a 4xx); null for any other failure. */
  readonly reason: string | null
}

function oneFailure({ label, reason }: PartFailure): string {
  const why = reason ? `: ${reason.replace(/\.+$/, '')}` : ''
  return `${label} was not saved${why}.`
}

/** The sentence a Save that failed reports: each failed part by name, and whether the rest was saved. */
export function notSavedMessage(failures: readonly PartFailure[], savedCount: number): string {
  const rest = savedCount > 0 ? [EVERYTHING_ELSE_SAVED] : []
  return [...failures.map(oneFailure), ...rest].join(' ')
}
