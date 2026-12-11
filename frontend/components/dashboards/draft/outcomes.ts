/**
 * PRD-300 §5.13 (US-213, US-214) — the pure readings the draft screens make: what a save said, in the frame's words,
 * and which parts of a dashboard a draft changes (marked "Changed, not saved").
 */
import { ROOT_ID } from '@/lib/a2ui/limits'
import { componentsById, feedKeyOf, feedsOf } from '@/lib/dashboards/document'
import {
  SAVED_MANAGERS_ONLY,
  SAVED_WAITING,
  SHOWN_NOW_OUTCOME,
  WAITING_BY_YOU,
  savedEveryone,
} from '@/lib/dashboards/labels'
import type { DashboardChange, PageMessage } from '@/lib/dashboards/types'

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
    return old === undefined || JSON.stringify(old) !== JSON.stringify(part) || feedChanged(feedKeyOf(part))
  })
  return new Set(changed.map((part) => part.id).filter((id) => id !== ROOT_ID))
}
