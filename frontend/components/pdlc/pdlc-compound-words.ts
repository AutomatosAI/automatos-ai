/** What a lesson is, and what keeping it does, in words for someone who does not read code. */
import type { StatusVariant } from '@/components/shared'
import type { PdlcCompoundDecision, PdlcCompoundLearning } from '@/lib/api/pdlc-compound'

export type CompoundFilter = 'ALL' | PdlcCompoundDecision

export const FILTER_WORDS: Readonly<Record<CompoundFilter, string>> = {
  ALL: 'All',
  ACCEPT: 'Passed the checks',
  SUPERSEDE_REQUIRED: 'Disagrees with an older rule',
  HOLD_FOR_HUMAN: 'Needs a closer look',
  REJECT: 'Turned down by the checks',
}

interface Badge {
  readonly words: string
  readonly status: StatusVariant
}

const ENDED: Readonly<Record<string, Badge>> = {
  merged: { words: 'Kept: in the rules', status: 'success' },
  applied_to_memory: { words: 'Kept', status: 'success' },
  superseded: { words: 'Replaced by a newer one', status: 'neutral' },
}

const OPEN: Readonly<Record<PdlcCompoundDecision, Badge>> = {
  ACCEPT: { words: 'Ready to keep', status: 'success' },
  SUPERSEDE_REQUIRED: { words: FILTER_WORDS.SUPERSEDE_REQUIRED, status: 'warning' },
  HOLD_FOR_HUMAN: { words: FILTER_WORDS.HOLD_FOR_HUMAN, status: 'info' },
  REJECT: { words: FILTER_WORDS.REJECT, status: 'error' },
}

/** One badge: where the lesson ended up, and until then what the checks said. */
export function lessonBadge({ status, decision, proposed_pr_url: proposed }: PdlcCompoundLearning): Badge {
  if (ENDED[status]) return ENDED[status]
  if (status === 'rejected') return decision === 'REJECT' ? OPEN.REJECT : { words: 'Dropped', status: 'neutral' }
  if (status === 'patch_proposed') {
    return { words: proposed ? 'Proposed' : 'Written out', status: 'info' }
  }
  return OPEN[decision] ?? { words: 'We could not tell where this stands', status: 'neutral' }
}

const NOT_CHECKED = 'It could not be checked against the older rules.'
const UNSURE_SOURCE = 'It is not clear enough where it came from.'
const SAID_ALREADY = 'A rule already says this.'

const WHY: Readonly<Record<string, string>> = {
  accepted_verified: 'It passed the automatic checks.',
  secret_detected: 'It looks as if it holds a password or a key.',
  disallowed_target_artifact: 'It would change a file that lessons may not change.',
  missing_provenance: UNSURE_SOURCE,
  unverified_provenance: UNSURE_SOURCE,
  trivial_noise: 'It is too small or too vague to be a rule.',
  stale_path: 'It mentions files that are no longer there.',
  duplicate_verbatim: SAID_ALREADY,
  duplicate_entailed: SAID_ALREADY,
  nli_unavailable: NOT_CHECKED,
  nli_invalid_response: NOT_CHECKED,
  nli_error: NOT_CHECKED,
}

export function lessonWhy(reason: string | null): string | null {
  if (!reason) return null
  if (reason.startsWith('contradiction')) return 'It disagrees with an older rule.'
  return WHY[reason] ?? null
}

const MEMORY_TARGET = /^workspace_memory\/[a-z0-9][a-z0-9._-]{0,80}\.md$/

/** A workspace note is saved straight away. Anything else is a change to a file that a person has to make. */
function keepDoes(item: PdlcCompoundLearning, canAct: boolean): string {
  if (!canAct) return 'It waits for an editor or admin to keep it or drop it.'
  if (MEMORY_TARGET.test(item.target_artifact.trim())) {
    return 'Keep saves it for your workspace, and it can be given to agents on later work.'
  }
  return 'Keep writes out the change to the rules. It does not send it to GitHub: someone has to add it there.'
}

function writtenOut(item: PdlcCompoundLearning, canAct: boolean): string {
  if (item.proposed_pr_url) return 'The change is proposed. Someone has to merge it on GitHub, and we have not heard yet that they did.'
  if (!canAct) return 'The change is not in the rules yet: someone has to add it. An editor or admin can open its text here.'
  return 'The change is not in the rules yet: someone has to add it. Press Keep to see the text again, under Details for engineers.'
}

function waitsForYes(canManage: boolean): string {
  return canManage
    ? 'You cannot keep it yet. To allow it to replace the older rule, write why and say yes below.'
    : 'You cannot keep it yet: an owner or admin has to allow it to replace the older rule first.'
}

/** What happened to it, or what Keep would do, or why Keep can't be pressed. */
export function lessonLine(item: PdlcCompoundLearning, { canAct, canManage }: { readonly canAct: boolean; readonly canManage: boolean }): string {
  const { status, decision } = item
  if (status === 'merged') return 'It is in the rules.'
  if (status === 'superseded') return 'A newer lesson replaced it, so it cannot be kept.'
  if (status === 'rejected') {
    return decision === 'REJECT'
      ? 'You cannot keep this one: the automatic checks turned it down.'
      : 'It was dropped, so it cannot be kept.'
  }
  if (decision === 'REJECT') return 'You cannot keep this one: the automatic checks turned it down.'
  if (decision === 'HOLD_FOR_HUMAN') return 'You cannot keep this one here: it could not be checked against the older rules.'
  if (status === 'applied_to_memory') return 'It is saved for your workspace.'
  if (decision === 'SUPERSEDE_REQUIRED' && item.supersede_approval_grant_id == null) return waitsForYes(canManage)
  if (status === 'patch_proposed') return writtenOut(item, canAct)
  return keepDoes(item, canAct)
}

/** A lesson that was kept here is retired for a newer one. Its line in a file, if it has one, stays until somebody removes it. */
export function olderRuleNote(item: PdlcCompoundLearning): string | null {
  if (item.decision !== 'SUPERSEDE_REQUIRED' || item.conflicting_rule_ids.length === 0) return null
  return item.conflicting_rule_ids.some((id) => !id.startsWith('learning:'))
    ? 'The older rule stays written down until someone takes it out.'
    : 'If the older rule is also written in a file, it stays there until someone takes it out.'
}
