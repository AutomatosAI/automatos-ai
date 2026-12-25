'use client'

/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — whether an open dashboard is being edited, for a
 * manager, as state. At rest the page is only the tiles; editing shows the tile frames (the editor in place,
 * ../edit/dashboard-editor.tsx) and the Tell Auto bar with its idea chips and its answer card.
 *
 * - Edit turns editing on and opens the editor. A tile's "Ask Auto about this tile" does the same and attaches the
 *   tile to the bar (`attachTile`); a tile's Remove takes it out as an unsaved change, which is edited too (once it is
 *   out: when that would replace a draft held elsewhere, editing waits for the person's answer).
 * - A change held for this dashboard (one Auto drafted, or kept by hand, not saved) keeps editing on: unsaved work is
 *   never hidden at rest.
 * - While editing, the editor is open whenever it can be: a sentence sent leaves it (Auto's change is drawn with its
 *   marks until Keep or Undo), and it opens again from the change held once Auto is done and nothing waits for Keep.
 * - Done ends editing; with something unsaved it asks first, and dropping it discards the change. Saving and Discard
 *   end editing too (`end`, `leave`).
 */
import { useEffect, useRef, useState } from 'react'

import type { HandChange } from '../draft/use-tell-auto'
import type { DashboardTools } from '../edit/use-dashboard-tools'

export interface EditMode {
  /** The dashboard is being edited: the frames and the Tell Auto bar are shown. */
  readonly on: boolean
  /** The change made by hand in the open editor, with the version it was made from, or null while there is none. */
  readonly hand: HandChange | null
  readonly setHand: (hand: HandChange | null) => void
  /** Done asked whether to drop an unsaved change. */
  readonly asking: boolean
  readonly setAsking: (asking: boolean) => void
  /** Edit. */
  readonly start: () => void
  /** Done: ends editing, asking first when something is not saved. */
  readonly done: () => void
  /** Ends editing and drops whatever is not saved (Done confirmed, Discard). */
  readonly leave: () => void
  /** Ends editing after a save, an approval or going back to a version: nothing is left to drop. */
  readonly end: () => void
  /** A tile's "Ask Auto about this tile": editing, with the tile attached to the bar. */
  readonly askAuto: (tileId: string) => void
  /** A tile's Remove: the tile taken out as an unsaved change. */
  readonly remove: (tileId: string) => void
}

/** Opens the editor again while editing, once Auto is done and no change waits for Keep or Undo. */
function useEditorOpenWhileEditing(on: boolean, tools: DashboardTools): void {
  const closed = tools.editing === null
  const running = tools.tell.sentences.turn.running
  const waiting = tools.tell.sentences.open !== null
  // `startEditing` is a new function each render: the latest is read, and the conditions decide when.
  const latest = useRef(tools.startEditing)
  latest.current = tools.startEditing
  const canOpen = tools.startEditing !== undefined
  useEffect(() => {
    if (on && closed && !running && !waiting && canOpen) latest.current?.()
  }, [on, closed, running, waiting, canOpen])
}

export function useEditMode(tools: DashboardTools): EditMode {
  const { tell } = tools
  const [chosen, setChosen] = useState(false)
  const [hand, setHand] = useState<HandChange | null>(null)
  const [asking, setAsking] = useState(false)
  const on = chosen || tell.held !== null
  useEditorOpenWhileEditing(on, tools)

  const end = () => {
    setChosen(false)
    setHand(null)
    setAsking(false)
  }
  const leave = () => {
    // Only a change held here, or a turn still running, is discarded: a draft held for another screen stays.
    if (tell.held !== null || tell.sentences.turn.running) tell.discard()
    else tell.attached.clear()
    tools.stopEditing()
    end()
  }
  const start = () => {
    setChosen(true)
    tools.startEditing?.()
  }
  return {
    on, hand, setHand, asking, setAsking, start, leave, end,
    done: () => (hand !== null || tell.held !== null ? setAsking(true) : leave()),
    askAuto: (tileId) => {
      start()
      tell.attachTile(tileId)
    },
    // Editing starts once the tile is out: while "Replace the waiting draft?" is open, the editor must not open on
    // the shown version, or it would keep the tile the person removed.
    remove: (tileId) => tell.remove(tileId, () => setChosen(true)),
  }
}
