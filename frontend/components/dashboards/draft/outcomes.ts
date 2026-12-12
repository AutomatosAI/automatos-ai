/**
 * PRD-300 §5.13 (US-213, US-214) — the pure readings the draft screens make: what a save said, in the frame's words,
 * which parts of a dashboard a draft changes (marked "Changed, not saved"), and the note a turn with Auto leaves.
 */
import { FULL_WIDTH, ROOT_ID } from '@/lib/a2ui/limits'
import { componentsById, feedKeyOf, feedsOf } from '@/lib/dashboards/document'
import {
  NOTHING_ADDED,
  NO_DRAFT_MADE,
  SAVED_MANAGERS_ONLY,
  SAVED_WAITING,
  SHOWN_NOW_OUTCOME,
  WAITING_BY_YOU,
  savedEveryone,
} from '@/lib/dashboards/labels'
import type { DashboardChange, PageComponent, PageMessage } from '@/lib/dashboards/types'

import type { TurnEnd } from './use-describe-turn'

const NONE: ReadonlySet<string> = new Set<string>()

/** A new dashboard saved: waiting for another manager where a version waits, else who can see it now. */
export function madeSentence(change: DashboardChange, workspace: string): string {
  if (change.waiting !== null) return SAVED_WAITING
  return change.dashboard.audience === 'managers' ? SAVED_MANAGERS_ONLY : savedEveryone(workspace)
}

/** A version saved: waiting for another manager where it waits, else shown at once. */
export function versionSentence(change: DashboardChange): string {
  return change.waiting !== null ? WAITING_BY_YOU : SHOWN_NOW_OUTCOME
}

/** A part as stored, with a `width` of `full` left out: absent means full, so the two are the same part. */
function withoutFullWidth(part: PageComponent): PageComponent {
  if (part.width !== FULL_WIDTH) return part
  const { width: _width, ...rest } = part
  return rest
}

/**
 * The ids of the parts in `draft` that are new or differ from `shown` (the whole part compared, as stored), with the
 * tiles whose feed's definition changed. The root holds every part, so it is never marked.
 */
export function changedIdsOf(shown: PageMessage | null, draft: PageMessage): ReadonlySet<string> {
  if (shown === null) return NONE
  const before = componentsById(shown)
  const feedsBefore = feedsOf(shown)
  const feedsAfter = feedsOf(draft)
  const feedChanged = (key: string | null) =>
    key !== null && JSON.stringify(feedsBefore[key] ?? null) !== JSON.stringify(feedsAfter[key] ?? null)
  const changed = draft.createSurface.components.filter((part) => {
    const old = before.get(part.id)
    return old === undefined || JSON.stringify(withoutFullWidth(old)) !== JSON.stringify(withoutFullWidth(part)) || feedChanged(feedKeyOf(part))
  })
  return new Set(changed.map((part) => part.id).filter((id) => id !== ROOT_ID))
}

export interface Note {
  readonly words: string
  readonly after?: string
}

/** The note a turn leaves, or null for one that ended with a draft and no words. */
export function noteOf(end: TurnEnd, hadDraft: boolean): Note | null {
  const { outcome, words } = end
  if (outcome.kind === 'drafted') return words === '' ? null : { words }
  if (outcome.kind === 'no_draft') return { words: words === '' ? outcome.sentence : words, after: hadDraft ? NOTHING_ADDED : NO_DRAFT_MADE }
  if (outcome.kind === 'unreadable') return { words: outcome.sentence }
  return null
}
