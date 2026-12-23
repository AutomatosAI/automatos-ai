/**
 * PRD-316 §7 — what a ticket says about a change, in plain words.
 */
import type { ChangeExecutorView, ChangeState, ChangeSummary, TemplateParam } from '@/lib/api/changes'
import type { Risk } from '@/lib/changes/approval'
import { settingsSectionHref } from '@/lib/settings/sections'

/** The approval keys card in Settings → Phones & devices. */
export const APPROVAL_KEYS_ANCHOR = 'approval-keys'
export const APPROVAL_KEYS_HREF = settingsSectionHref('phones-devices', { hash: APPROVAL_KEYS_ANCHOR })

const MINUTE = 60
const MS = 1_000

/** The Executor's codes for "somebody else changed the target since this was written", and "its time ran out". */
const TARGET_CHANGED = 'target_state_changed'
const TOO_LATE = 'expired'
/** A refusal that asking for the same change again can get past. */
const WORTH_ASKING_AGAIN: readonly (string | null)[] = [TARGET_CHANGED, TOO_LATE]

export const CHANGES_HEADING = 'Changes to your systems'
export const ASK_FOR_A_CHANGE = 'Ask for a change'
export const READ_IT = 'Read the change'
export const HIDE_IT = 'Hide the change'
export const READ_AND_SIGN = 'Read and sign'
export const DRAFT_AGAIN = 'Draft again'
export const LOAD_FAILED = 'Could not load this change.'
export const LIST_FAILED = 'Could not load the changes on this ticket.'
export const TRY_AGAIN = 'Try again'
export const SIGN = 'Sign and approve'
export const SIGNING = 'Waiting for your passkey…'
export const DECLINE = 'Decline'
export const TAKE_BACK = 'Take back the approval'
/** `audience` is the Executor the approval names, so it counts nowhere else. */
export const whatSigningDoes = (audience: string): string =>
  `Signing approves exactly what is shown above, for the Executor ${audience}, and nothing else. Your device asks for your fingerprint, your face or its PIN.`
export const WORKED_OUT_AGAIN = 'The Executor works both out again from the patch in the record before it touches anything, and refuses if they differ from what is shown here.'
export const ONLY_DECIDERS = 'An owner, admin or editor of this workspace can sign this change.'
export const NO_KEY_YET = 'You need an approval key to sign. It is a passkey on your phone, your laptop or a security key.'
export const ADD_A_KEY = 'Add an approval key'
export const NO_KEY_FITS = 'None of your approval keys can sign this change:'
export const SEE_YOUR_KEYS = 'See your approval keys'
export const SIGNED_DONE = 'Signed. The Executor applies it on its next pass.'
export const SIGNED_ONE_MORE = 'Signed. One more person has to sign before it is applied.'
export const DECLINED_DONE = 'Declined.'
export const ASKED_AGAIN = 'Asked again. The Executor writes the change on its next pass.'
export const ASKED = 'Asked. The Executor writes the exact change on its next pass.'

export const RISK_WORDS: Readonly<Record<Risk, string>> = { low: 'Low risk', medium: 'Medium risk', high: 'High risk' }

const STATE_WORDS: Readonly<Record<ChangeState, string>> = {
  requested: 'Asked for', drafted: 'Waiting for a signature', signed: 'Signed', applying: 'Being applied', applied: 'Applied',
  held: 'Held', verified: 'Verified', rolling_back: 'Being undone', rolled_back: 'Undone', rollback_blocked: 'Could not be undone',
  refused: 'Refused', declined: 'Declined', expired: 'Not applied in time',
}
export const stateWord = (state: ChangeState): string => STATE_WORDS[state]

const HISTORY_WORDS: Readonly<Record<ChangeState, string>> = { ...STATE_WORDS, drafted: 'Written by the Executor' }
export const historyWord = (state: ChangeState): string => HISTORY_WORDS[state]

export type Tone = 'info' | 'warning' | 'success' | 'destructive' | 'resting'
const TONES: Readonly<Record<ChangeState, Tone>> = {
  requested: 'info', drafted: 'warning', signed: 'info', applying: 'info', applied: 'info', held: 'warning', verified: 'success',
  rolling_back: 'warning', rolled_back: 'warning', rollback_blocked: 'destructive', refused: 'destructive', declined: 'resting',
  expired: 'resting',
}
export const toneOf = (state: ChangeState): Tone => TONES[state]

/** "22 Dec, 14:03" in this person's own time zone. */
export function whenWords(at: string | number | null): string {
  const date = at === null ? null : new Date(typeof at === 'number' ? at * MS : at)
  if (date === null || Number.isNaN(date.getTime())) return 'an unknown time'
  return date.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}

/** "10 minutes", or "90 seconds" when it is not a whole number of minutes. */
export function lengthWords(seconds: number): string {
  const [count, unit] = seconds % MINUTE === 0 ? [seconds / MINUTE, 'minute'] : [seconds, 'second']
  return `${count} ${unit}${count === 1 ? '' : 's'}`
}

export const wasSigned = (change: ChangeSummary): boolean => change.history.some((step) => step.state === 'signed')

const NOT_IN_TIME = 'Not applied in time. Nothing was changed.'

function refusedWords(change: ChangeSummary): string {
  if (!wasSigned(change)) return 'The Executor did not write this change. Nothing was drafted.'
  if (change.outcome.code === TARGET_CHANGED) return 'The repository changed after you approved this. Nothing was applied.'
  if (change.outcome.code === TOO_LATE) return NOT_IN_TIME
  return 'The Executor refused this change. Nothing was applied.'
}

function draftedWords(change: ChangeSummary): string {
  const missing = change.signers_needed - change.signatures.length
  if (change.signatures.length === 0) return `The exact change is written. It needs ${missing === 1 ? 'one signature' : `the signatures of ${missing} people`}.`
  const names = change.signatures.map((signature) => signature.name ?? 'Someone').join(' and ')
  return `${names} signed. It still needs ${missing === 1 ? 'one more person' : `${missing} more people`}.`
}

/** Core ends these itself, and says how in `outcome.detail`: whether it was in time, or may still be applied. */
const ENDED_BY_CORE: readonly ChangeState[] = ['declined', 'expired']

/** What the Executor said about it, under the sentence. How core ended one is the sentence itself. */
export const executorSaid = ({ state, outcome }: ChangeSummary): string | null =>
  (ENDED_BY_CORE.includes(state) ? null : outcome.detail)

/** Where the change stands, in one sentence. */
export function standingWords(change: ChangeSummary): string {
  switch (change.state) {
    case 'requested': return 'Waiting for the Executor to write the exact change.'
    case 'drafted': return draftedWords(change)
    case 'signed': return `Signed. The Executor has until ${whenWords(change.approval_ends_at)} to apply it.`
    case 'applying': return 'The Executor is applying it.'
    case 'applied': return `Applied. The check runs for ${lengthWords(change.asked.window_seconds)}.`
    case 'held': return 'Applied, but the check cannot be judged yet. Someone may have to look.'
    case 'verified': return 'Applied, and the check passed.'
    case 'rolling_back': return 'The check failed, so the change is being undone.'
    case 'rolled_back': return 'The check failed, and the change was undone.'
    case 'rollback_blocked': return 'The check failed, and undoing the change would write over other work. Someone has to look.'
    case 'refused': return refusedWords(change)
    case 'declined':
    case 'expired': return change.outcome.detail ?? `${stateWord(change.state)}.`
  }
}

/** Why a change may wait: its Executor is paused or has gone quiet. Null when it is neither. */
export function executorProblem({ id, paused, quiet, last_seen_at: seen }: ChangeExecutorView): string | null {
  if (quiet) return seen === null ? `The Executor ${id} is not connected.` : `The Executor ${id} has not been in touch since ${whenWords(seen)}.`
  return paused ? `The Executor ${id} is paused. It writes and applies nothing until it is started again.` : null
}

/** Whether asking for the same change again is the way on. */
export const canDraftAgain = (change: ChangeSummary): boolean =>
  change.state === 'expired' || (change.state === 'refused' && WORTH_ASKING_AGAIN.includes(change.outcome.code))

/** What a template's value may be, under its field. */
export function limitWords(param: TemplateParam): string {
  if (param.type === 'int') return `A whole number from ${param.min} to ${param.max}.`
  if (param.type === 'enum') return 'One of the values the Executor allows.'
  return `At most ${param.max_length} characters, in the form ${param.pattern}`
}
