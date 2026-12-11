'use client'

/**
 * PRD-300 §5.14 (US-210) — what the page tells every tile of a dashboard, in one React context. The screens fill
 * it (the open dashboard, the draft, the editor); the tiles read it. The A2UI renderer portals each component
 * into its host element, and a portal keeps React context, so a tile drawn by the library reads this provider.
 *
 * Without a provider a tile is inert: not a manager, nothing refreshing, nothing changed or selected, no handler,
 * so no menu.
 */
import { createContext, useContext, type ReactNode } from 'react'

export type TileContextValue = {
  /** The viewer manages this workspace. */
  canManage: boolean
  /** A refresh was asked: tiles whose source is a connected app say "Refreshing". */
  refreshing: boolean
  /** Component ids changed and not saved. */
  changedIds: ReadonlySet<string>
  selectedId: string | null
  onRefresh?: () => void
  onHowMade?: (componentId: string) => void
  onChangeTile?: (componentId: string) => void
  onRemoveTile?: (componentId: string) => void
}

const NOTHING_CHANGED: ReadonlySet<string> = new Set<string>()

/** A tile with no page around it: it draws what it holds and offers nothing. */
export const INERT_TILE: TileContextValue = Object.freeze({
  canManage: false,
  refreshing: false,
  changedIds: NOTHING_CHANGED,
  selectedId: null,
})

const TileContext = createContext<TileContextValue>(INERT_TILE)

export function TileProvider({ value, children }: { value: TileContextValue; children: ReactNode }) {
  return <TileContext.Provider value={value}>{children}</TileContext.Provider>
}

/** What the page tells the tiles; inert outside a provider. */
export function useTileContext(): TileContextValue {
  return useContext(TileContext)
}
