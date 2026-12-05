/**
 * PRD-293 US-410 — the words of Settings → Blocked actions: the list of connected-app actions no agent,
 * Playbook or API call on this install may take.
 */
import { setWhenLine } from '@/components/settings/parts/parts-copy'

// The list's card
export const LIST_TITLE = 'Blocked actions'
export const LIST_LINE =
  'Connected-app actions no agent, Playbook or API call may run, in any workspace, whatever the policy mode. ' +
  'Buying credits, changing plans and deploying stay with a person, in the app’s own interface.'
export const LIST_LABEL = 'Action slugs, one per line'
export const LIST_HELP = 'Matched whatever the case. A save applies on the next call.'
export const UNREADABLE_STORED =
  'The stored list is not a JSON list of action slugs, so every connected-app action is refused until it is ' +
  'saved again. It is shown below as stored: rewrite it as one action slug per line, then save.'
export const NOT_SEEDED = 'The list of blocked actions is not in the database yet: run the pending migrations.'
export const NOTHING_BLOCKED = 'No action is blocked.'
export const REREAD_FAILED =
  'The list could not be read again, so the one shown may not be the one in force. It cannot be changed until it ' +
  'has been read again.'
export const REREAD_RETRY = 'Retry'
/** Why a save is refused while the list shown may not be the one stored. */
export const REREAD_FIRST = 'the list must be read again first, so a save does not undo a change it has not shown'

/** "8 actions" */
export function actionsCount(count: number): string {
  return count === 1 ? '1 action' : `${count} actions`
}

/** Under the editor, and the reason a save is refused, when a line is not an action slug. */
export function notSlugsLine(lines: readonly string[]): string {
  return `Not action slugs, so the list cannot be saved: ${lines.join(', ')}. Write one slug per line, in letters, digits and underscores.`
}

/** The list's name in "<label> was not saved." */
export const LIST_PART_LABEL = 'The blocked list'

// Saving an empty list
export const EMPTY_TITLE = 'Save an empty list?'
export const EMPTY_WARNING =
  'With no slugs on the list, every Composio action becomes runnable by any agent, Playbook or API call in ' +
  'every workspace, the Higgsfield billing actions included.'
export const EMPTY_CONFIRM = 'Save the empty list'
export const EMPTY_NOT_CONFIRMED = 'an empty list is saved only once you confirm it'

// The side column
export const FACTS_TITLE = 'On this install'

/** "8 actions are blocked now." */
export function blockedNowLine(count: number): string {
  if (count === 0) return NOTHING_BLOCKED
  return count === 1 ? '1 action is blocked now.' : `${count} actions are blocked now.`
}

/** What the list holds of the built-in list, and what was added to it. */
export function builtInLine(builtIn: number, missing: readonly string[]): string {
  if (builtIn === 0) return 'This install came with no built-in list.'
  if (missing.length === 0) return `All ${actionsCount(builtIn)} the install came with are on the list.`
  return `${missing.length} of the ${actionsCount(builtIn)} the install came with are not on the list: ${missing.join(', ')}.`
}

export function addedLine(added: number): string {
  return added === 0 ? 'Nothing was added to the built-in list.' : `${actionsCount(added)} added to the built-in list.`
}

/** How `setWhenLine` starts when it knows only who. */
const BY_ONLY = 'By '

/**
 * Who last saved the list here, and when, from the row's `set_at` and `set_by_name`: "Last changed on 12 October
 * 2026 by Mara Ilves.", "Last changed by Mara Ilves.", or null when the read says neither.
 */
export function lastChangedLine(at: string | null | undefined, by: string | null | undefined): string | null {
  const when = setWhenLine(at, by)
  if (when === null) return null
  return when.startsWith(BY_ONLY) ? `Last changed by ${when.slice(BY_ONLY.length)}.` : `Last changed on ${when}.`
}

export const UNREADABLE_FACT = 'The stored list cannot be read, so every connected-app action is refused.'

// Reset this section
export const RESET_TITLE = 'Reset this section'
export const RESET_LINE = 'The list goes back to the actions this install came with. You are asked first.'
export const RESET_CONFIRM_TITLE = 'Reset Blocked actions to the built-in list?'

/** "The list goes back to the 8 actions this install came with:" */
export function resetIntro(builtIn: number): string {
  return `The list goes back to the ${actionsCount(builtIn)} this install came with:`
}

export function blockedAgainLine(slug: string): string {
  return `Blocked again: ${slug}`
}

export function noLongerBlockedLine(slug: string): string {
  return `No longer blocked: ${slug}`
}

export const UNREADABLE_REPLACED = 'The unreadable stored value is replaced.'
export const RESET_NOTE = 'This applies on the next call and cannot be undone.'
export const RESET_TICK = 'I understand that the list goes back to the built-in actions.'
export const RESET_CONFIRM = 'Reset'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'The blocked actions stay blocked.'
