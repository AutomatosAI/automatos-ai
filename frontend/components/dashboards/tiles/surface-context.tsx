'use client'

/**
 * PRD-300 §5.14 (US-210) — what the surface measures and reads once for all its tiles: the dashboard's own width
 * (for `Columns`), and for each feed from a connected app, the app's name as the page declares it (`SHOPIFY`), so a
 * tile's "Connect …" goes to that app on the Tools page. Filled by the live surface; empty outside it.
 *
 * PRD-300 US-221: the same implementations draw a module's page. `look` says whose page it is, so `Stack`,
 * `Columns`, `Heading` and `Text` keep one implementation each and a module's page keeps the look it always had.
 */
import { createContext, useContext } from 'react'

/** Whose page the surface draws: a dashboard, or a module's page (components/described-pages/). */
export type SurfaceLook = 'dashboard' | 'module'

export interface SurfaceFacts {
  /** Whose page it is; a dashboard's unless the surface says otherwise. */
  readonly look: SurfaceLook
  /** The dashboard's width in px, or null until it is measured. */
  readonly width: number | null
  /** Feed key → the app a tool feed reads, as declared. */
  readonly appOfFeed: Readonly<Record<string, string>>
}

const NO_FACTS: SurfaceFacts = Object.freeze({ look: 'dashboard', width: null, appOfFeed: Object.freeze({}) })

export const SurfaceFactsContext = createContext<SurfaceFacts>(NO_FACTS)

export function useSurfaceFacts(): SurfaceFacts {
  return useContext(SurfaceFactsContext)
}
