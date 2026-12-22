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

/**
 * PRD-300, the "Tell Auto" bar (A3): how a tile is marked while Auto works on it (`changing`), after its answer
 * (`changed`, `new`, `leaving`) and once kept, not saved (`kept`, `kept_new`).
 */
export type TileMark = 'changing' | 'changed' | 'new' | 'leaving' | 'kept' | 'kept_new'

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
  onRemoveTile?: (componentId: string) => void
  /** The "Tell Auto" bar: the tiles attached to the next sentence. */
  attachedIds?: ReadonlySet<string>
  /** The "Tell Auto" bar: each marked tile's mark, over `changedIds`. */
  marks?: ReadonlyMap<string, TileMark>
  /** The tile menu's "Ask Auto about this tile": attaches the tile to the bar. */
  onAskAuto?: (componentId: string) => void
  /** The bar's "Attach a tile" waits for a tile: a click on one (or Enter on it) attaches it. */
  onPickTile?: (componentId: string) => void
  /** PRD-308 Wave 4: start or reuse an agent investigation for a live telemetry tile. */
  onInvestigateSpike?: (feedKey: string) => void
  /** PRD-308 Wave 4: feed key currently submitting an investigate request (prevents double-click). */
  investigatingFeed?: string | null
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
