'use client'

/**
 * PRD-300 §5.13 (US-213, US-214) — putting a draft in Data's store for this workspace, and putting back what the store
 * held before a turn that was stopped (so a stopped turn keeps nothing, and a draft held elsewhere is not dropped).
 *
 * `mark` counts the drafts this screen dropped (discarded or saved). A turn takes it as it begins; a turn that ends
 * after a drop changes nothing, so a discarded or saved draft is never put back.
 *
 * `baseVersion` is the shown version a change to an open dashboard is made from: every draft this screen puts is held
 * with it, so its save is refused when someone saved since (null for a new dashboard). A draft made from another
 * version than the one shown now, such as a change made by hand before someone saved, is put with that version
 * (`madeFrom`).
 */
import { useRef } from 'react'

import { useDraftStore, type HeldDraft } from '@/lib/dashboards/draft-store'
import type { DashboardDraft } from '@/lib/dashboards/types'

export interface Holding {
  readonly put: (draft: DashboardDraft, chatId: string | null, madeFrom?: string | null) => void
  readonly restore: (before: HeldDraft | null) => void
  /** Drops the draft held: discarded or saved. */
  readonly clear: () => void
  /** How many drafts this screen has dropped so far. */
  readonly mark: () => number
}

export function useHolding(workspaceId: string | undefined, baseVersion: string | null = null): Holding {
  const hold = useDraftStore((state) => state.hold)
  const clearStore = useDraftStore((state) => state.clear)
  const dropped = useRef(0)
  const put = (draft: DashboardDraft, chatId: string | null, madeFrom: string | null = baseVersion) => {
    if (workspaceId !== undefined) hold({ workspaceId, draft, chatId, ...(madeFrom === null ? {} : { baseVersion: madeFrom }) })
  }
  const restore = (before: HeldDraft | null) => (before === null ? clearStore() : hold(before))
  const clear = () => {
    dropped.current += 1
    clearStore()
  }
  return { put, restore, clear, mark: () => dropped.current }
}
