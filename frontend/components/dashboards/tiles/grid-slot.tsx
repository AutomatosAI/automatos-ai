'use client'

/**
 * PRD-300 D23 (editing in place) — a part's place on a dashboard's 12-column grid.
 *
 * On a dashboard's look, the root `Stack` and a `Section` draw their children on a grid of 12 columns (./layout-views.tsx)
 * and say so to them through `OnGridContext`; a `Columns` says the opposite to its own children, whose widths it
 * ignores, and a module's page never says it at all. Each part's implementation (lib/a2ui/implementations.tsx) wraps
 * itself in `GridSlot` with its own `width`.
 *
 * Where the span goes. The renderer draws each child inside its own host element with `display: contents`, which has
 * no box of its own, so the grid lays out the first element that does have one. `GridSlot` is that element: a `div`
 * inside the host, spanning the part's columns (./columns-rule.ts `spanFor`, by the dashboard's measured width). It is
 * itself a one-column grid, so the part inside it (a tile's frame, a heading, a section) fills its cell and the
 * tiles of one row keep one height. A part that draws nothing (a heading whose bound words are not there yet) leaves
 * the slot empty, and an empty slot is not drawn, so it takes no row and no gap. Off the grid, `GridSlot` adds nothing.
 *
 * PRD-300 D24: while the dashboard is edited (./part-editing.tsx), the slot draws its part inside the editor's frame,
 * on the grid or off it (a part of a row the editor kept), so every part has one frame.
 */
import { createContext, useContext, type ReactNode } from 'react'

import type { PartWidth } from '@/lib/a2ui/limits'

import { drawnWidth, spanFor } from './columns-rule'
import { usePartEditing } from './part-editing'
import { useSurfaceFacts } from './surface-context'

/** Whether the parts drawn here sit directly on a dashboard's 12-column grid. */
export const OnGridContext = createContext<boolean>(false)

/** Each span as a literal class, so Tailwind keeps it. */
const SPAN_CLASSES: Readonly<Record<number, string>> = {
  3: 'col-span-3',
  4: 'col-span-4',
  6: 'col-span-6',
  8: 'col-span-8',
  12: 'col-span-12',
}
const FULL_SPAN_CLASS = 'col-span-12'

/**
 * Draws the part `id` in the columns `width` spans when it sits on a dashboard's grid, as it is otherwise; in its edit
 * frame while the dashboard is edited.
 */
export function GridSlot({ id, width, children }: { id: string; width: PartWidth | undefined; children: ReactNode }) {
  const onGrid = useContext(OnGridContext)
  const editing = usePartEditing()
  const { width: measured } = useSurfaceFacts()
  const part = editing === null ? children : editing.frame(id, children)
  if (!onGrid) return <>{part}</>
  const span = spanFor(width, measured)
  return (
    <div
      data-width={drawnWidth(width, measured)}
      data-span={span}
      className={`${SPAN_CLASSES[span] ?? FULL_SPAN_CLASS} grid min-w-0 grid-cols-1 empty:hidden`}
    >
      {part}
    </div>
  )
}

/** Says to the parts under it whether they sit on a dashboard's grid. */
export function OnGrid({ on, children }: { on: boolean; children: ReactNode }) {
  return <OnGridContext.Provider value={on}>{children}</OnGridContext.Provider>
}
