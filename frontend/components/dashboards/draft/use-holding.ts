'use client'

/**
 * PRD-300 §5.13 (US-213, US-214) — putting a draft in Data's store for this workspace, and putting back what the store
 * held before a turn that was stopped (so a stopped turn keeps nothing, and a draft held elsewhere is not dropped).
 */
import { useDraftStore, type HeldDraft } from '@/lib/dashboards/draft-store'
import type { DashboardDraft } from '@/lib/dashboards/types'

export interface Holding {
  readonly put: (draft: DashboardDraft, chatId: string | null) => void
  readonly restore: (before: HeldDraft | null) => void
  readonly clear: () => void
}

export function useHolding(workspaceId: string | undefined): Holding {
  const hold = useDraftStore((state) => state.hold)
  const clear = useDraftStore((state) => state.clear)
  const put = (draft: DashboardDraft, chatId: string | null) => {
    if (workspaceId !== undefined) hold({ workspaceId, draft, chatId })
  }
  const restore = (before: HeldDraft | null) => (before === null ? clear() : hold(before))
  return { put, restore, clear }
}
