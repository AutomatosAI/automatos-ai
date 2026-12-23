'use client'

/**
 * PRD-300 §5.13 (US-213) — what saving a draft said, carried to the dashboard it opens: "Save this dashboard" makes
 * the dashboard on the Dashboards page and then opens it, and the open dashboard says the outcome (shown to whom, or
 * waiting for another manager) once, in the frame's words. In memory only; the open dashboard takes it when it mounts.
 */
import { create } from 'zustand'

export interface SavedOutcome {
  readonly workspaceId: string
  readonly dashboardId: string
  readonly sentence: string
}

interface SavedOutcomeStore {
  readonly outcome: SavedOutcome | null
  readonly say: (outcome: SavedOutcome) => void
  readonly clear: () => void
}

export const useSavedOutcomeStore = create<SavedOutcomeStore>((set) => ({
  outcome: null,
  say: (outcome) => set({ outcome }),
  clear: () => set({ outcome: null }),
}))

/** The sentence waiting for `dashboardId` in `workspaceId`, or null. */
export function outcomeFor(outcome: SavedOutcome | null, workspaceId: string | undefined, dashboardId: string): string | null {
  return outcome !== null && outcome.workspaceId === workspaceId && outcome.dashboardId === dashboardId ? outcome.sentence : null
}
