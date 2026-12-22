'use client'

/**
 * PRD-300 §5.13 (US-209, US-213) — a draft kept between two screens: the draft Auto handed over in a chat elsewhere
 * (its card opens it on the Dashboards page), or a starting point opened as a draft. One draft at a time, for one
 * workspace: a draft held for another workspace reads as none, so switching workspaces never shows it. Kept in
 * memory only, never in the browser's storage: a draft is nothing saved, and a reload drops it.
 */
import { create } from 'zustand'

import type { DashboardDraft } from './types'

/**
 * A draft as held: the workspace it is for, the chat it came from (null for a starting point), and for a change to a
 * dashboard the shown version it was made from (`baseVersion`; null or left out when not known, as for a draft handed
 * over in a chat): its save is refused when someone saved since.
 */
export interface HeldDraft {
  readonly workspaceId: string
  readonly draft: DashboardDraft
  readonly chatId: string | null
  readonly baseVersion?: string | null
}

interface DraftStore {
  readonly held: HeldDraft | null
  /** Holds `held`, replacing any draft held before. */
  readonly hold: (held: HeldDraft) => void
  /** Drops the draft held, saved or discarded. */
  readonly clear: () => void
}

export const useDraftStore = create<DraftStore>((set) => ({
  held: null,
  hold: (held) => set({ held }),
  clear: () => set({ held: null }),
}))

/** The draft held for `workspaceId`, or null. */
export function heldDraftFor(held: HeldDraft | null, workspaceId: string | undefined): HeldDraft | null {
  return held !== null && workspaceId !== undefined && held.workspaceId === workspaceId ? held : null
}

/** The draft held for `workspaceId`, as a React hook. */
export function useHeldDraft(workspaceId: string | undefined): HeldDraft | null {
  return useDraftStore((state) => heldDraftFor(state.held, workspaceId))
}
