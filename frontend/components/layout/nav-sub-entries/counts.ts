/**
 * PRD-292 §4.4 (US-106, D2, D3) — the counts core's own menus draw beside three of Command
 * Centre's sub-entries, as plain data: which sub-entries, how a read becomes a count, and who is
 * asked for the questions read (anyone with a workspace role).
 *
 * - Summary (`cmd/summary`): the Needs-you total, the number Summary's Needs you list counts.
 * - Questions (`cmd/questions`): the open questions, as the page's Questions tab counts them.
 * - Watchlist (`cmd/watchlist`): the live watches.
 *
 * A count that is zero, still loading or failed is left out of the map, so nothing is drawn for it.
 * Themes get none: the SDK carries no count (D2).
 */

/** The entry whose sub-entries carry counts. */
export const COUNTED_ENTRY_ID = 'cmd'

export const SUMMARY_COUNT_ID = 'cmd/summary'
export const QUESTIONS_COUNT_ID = 'cmd/questions'
export const WATCHLIST_COUNT_ID = 'cmd/watchlist'

/** A count by sub-entry id; a sub-entry not named has none. */
export type SubEntryCounts = Readonly<Record<string, number>>

export const NO_COUNTS: SubEntryCounts = Object.freeze({})

/**
 * The workspace roles the questions list answers: every role (PRD-292, owner's decision of 4 Dec
 * 2026: questions are read by every workspace role and answered by members too; the server's
 * `require_workspace_question_reader`). Someone with no role is refused, so the menu never asks
 * for it on their behalf.
 */
const QUESTION_READER_ROLES: readonly string[] = ['owner', 'admin', 'editor', 'member', 'viewer']

/** Whether the menu may read the open questions for someone with `workspaceRole` (no role or an unknown one: no). */
export function mayReadQuestions(workspaceRole: string | null | undefined): boolean {
  return workspaceRole != null && QUESTION_READER_ROLES.includes(workspaceRole)
}

/** What a react-query read hands the menu: its data, and whether its last fetch failed. */
export interface CountRead<T> {
  readonly data?: T
  readonly isError: boolean
}

/** The number `pick` reads from `read`, or 0 while it is loading or after it failed. */
export function countOf<T>(read: CountRead<T> | undefined, pick: (data: T) => number): number {
  if (read === undefined || read.isError || read.data === undefined) return 0
  return pick(read.data)
}

/** The three numbers, as read (0 where there is none). */
export interface CountValues {
  readonly needsYou: number
  readonly questions: number
  readonly watches: number
}

/** The frozen map from sub-entry id to count, keeping only the counts above zero. */
export function subEntryCounts({ needsYou, questions, watches }: CountValues): SubEntryCounts {
  const pairs: readonly (readonly [string, number])[] = [
    [SUMMARY_COUNT_ID, needsYou],
    [QUESTIONS_COUNT_ID, questions],
    [WATCHLIST_COUNT_ID, watches],
  ]
  return Object.freeze(Object.fromEntries(pairs.filter(([, count]) => count > 0)))
}

/** The count to draw beside `childId`, or 0 for none. */
export function countFor(counts: SubEntryCounts, childId: string): number {
  return Object.prototype.hasOwnProperty.call(counts, childId) ? counts[childId] : 0
}
