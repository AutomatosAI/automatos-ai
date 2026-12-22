'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — "Show the figures" (the 14 Dec ruling 4): a chart's tile offers, in its
 * menu, to swap the chart for a table of its figures in place, and back. Anyone may, manager or not.
 *
 * The frame (./tile-frame.tsx) holds whether its tile shows the table and hands it down in a context, with the feed's
 * shaped data (a scatter's footer reads its `total`). A chart offers the item while it has figures to show; the menu
 * (./tile-menu.tsx) shows it only then, so a figure, a list or a table never gets it.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'

import type { FeedData } from '@/lib/dashboards/types'

interface FiguresContextValue {
  /** True while the tile shows its figures as a table. */
  readonly asTable: boolean
  /** The feed's shaped data, or undefined. */
  readonly data: FeedData | null | undefined
  /** A chart says whether it has figures to offer. */
  readonly offer: (on: boolean) => void
}

const NO_FRAME: FiguresContextValue = Object.freeze({ asTable: false, data: undefined, offer: () => undefined })
const FiguresContext = createContext<FiguresContextValue>(NO_FRAME)

/** What the menu is told: whether a chart offers its figures, which way it shows them, and the swap. */
export interface FiguresItem {
  readonly asTable: boolean
  readonly toggle: () => void
}

/** The frame's side: the state, the context's value and the menu's item (undefined while nothing is offered). */
export function useFiguresState(data: FeedData | null | undefined) {
  const [asTable, setAsTable] = useState(false)
  const [offered, setOffered] = useState(false)
  const toggle = useCallback(() => setAsTable((shown) => !shown), [])
  const value = useMemo<FiguresContextValue>(() => ({ asTable, data, offer: setOffered }), [asTable, data])
  const item: FiguresItem | undefined = offered ? { asTable, toggle } : undefined
  return { value, item }
}

export function FiguresProvider({ value, children }: { value: FiguresContextValue; children: ReactNode }) {
  return <FiguresContext.Provider value={value}>{children}</FiguresContext.Provider>
}

/** A chart's side: offers its figures while `offered`; says whether to draw them as a table, and the feed's data. */
export function useTileFigures(offered: boolean): { readonly asTable: boolean; readonly data: FeedData | null | undefined } {
  const { asTable, data, offer } = useContext(FiguresContext)
  useEffect(() => {
    offer(offered)
    return () => offer(false)
  }, [offer, offered])
  return { asTable: asTable && offered, data }
}
