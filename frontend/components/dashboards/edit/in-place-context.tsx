'use client'

/**
 * PRD-300 D24 (editing in place) — what every part's edit frame is told by the editor, in one React context: the
 * copy being changed and how to change it, the last refusal, what is being dragged and where it would land, whose
 * "More" is open, and what Remove, Ask Auto and "Say it to Auto" do. The editor (./dashboard-editor.tsx) fills it;
 * the frames (./part-frame.tsx) and the titles (./inline-title.tsx) read it, inside the surface: the renderer portals
 * each part into its host element, and a portal keeps React context.
 *
 * The state lives with the editor, outside the surface, because a changed copy draws the surface again from the start:
 * an open "More" and a drag in progress stay open across it.
 */
import { createContext, useContext } from 'react'

import type { FeedStates, PageMessage } from '@/lib/dashboards/types'

import type { DropAxis, DropPlace, DropTarget } from './in-place-model'
import type { Edit, Refusal } from './use-dashboard-editor'

/** Where the part being dragged would land: drawn on the part it is over. */
export interface DropMark {
  readonly id: string
  readonly place: DropPlace
  readonly axis: DropAxis
}

export interface InPlace {
  /** The copy as changed. */
  readonly message: PageMessage
  /** The latest state of each source, for what a tile shows. */
  readonly feeds: FeedStates
  readonly refused: Refusal | null
  readonly apply: (edit: Edit, at: string) => void
  /** The part being dragged, or null. */
  readonly dragging: string | null
  readonly mark: DropMark | null
  readonly startDrag: (id: string) => void
  readonly endDrag: () => void
  /** Marks where the dragged part would land; null takes the mark away (over the dragged part itself). */
  readonly markDrop: (mark: DropMark | null) => void
  /** Takes the mark off the part `id`, when it is there. */
  readonly unmark: (id: string) => void
  readonly drop: (target: DropTarget) => void
  /** The part whose "More" is open, or null. */
  readonly more: string | null
  readonly openMore: (id: string | null) => void
  /** Removes a part; a section after asking. */
  readonly remove: (id: string) => void
  /** "Ask Auto" on a part: the "Tell Auto" bar takes the part (a no-op until the bar is there). */
  readonly onAskAuto: (partId: string) => void
  /** "Say it to Auto" in a tile's "What it shows": the panel for that tile. */
  readonly onSayToAuto: (componentId: string) => void
}

export const InPlaceContext = createContext<InPlace | null>(null)

/** The editor's state for the frames, or null outside the editor. */
export function useInPlace(): InPlace | null {
  return useContext(InPlaceContext)
}
