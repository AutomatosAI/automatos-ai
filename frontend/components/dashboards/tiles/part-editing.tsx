'use client'

/**
 * PRD-300 D24 (editing in place) — the one point where a dashboard being edited reaches its parts. The editor
 * (components/dashboards/edit/) fills this context while the dashboard is edited; the parts read it. Outside the
 * editor it is empty, and every part draws as it always does.
 *
 * - `frame`: draws a part inside its edit frame (the handle, the width and kind chips, Remove, More, Ask Auto). Each
 *   part's place on the grid (./grid-slot.tsx) asks for it, so every part gets one frame, wherever it sits.
 * - `title`: draws a part's title (a tile's label, a section's title, a heading's words) as a title that is changed by
 *   clicking it. The tile's frame, a section and a heading ask for it in place of their own title.
 *
 * Tiles never import the editor: the editor hands its drawing in through here, so the parts stay the same code on
 * the open dashboard, a draft and a module's page.
 */
import { createContext, useContext, type ReactNode } from 'react'

/** A part's title as the part draws it, for the editor to draw as one that changes. */
export interface TitleSlot {
  /** The id of the part the title names. */
  readonly id: string
  readonly words: string
  /** The heading's look, kept while it is edited. */
  readonly className: string
  /** The heading's level: 2 for a heading or a section, 3 for a tile. */
  readonly level: 2 | 3
  /** The heading's own id, where the part is named by it (a section). */
  readonly headingId?: string
}

export interface PartEditing {
  readonly frame: (id: string, part: ReactNode) => ReactNode
  readonly title: (slot: TitleSlot) => ReactNode
}

export const PartEditingContext = createContext<PartEditing | null>(null)

/** How the dashboard is edited, or null when it is not. */
export function usePartEditing(): PartEditing | null {
  return useContext(PartEditingContext)
}
