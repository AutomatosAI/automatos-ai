'use client'

/**
 * PRD-300 D24 (editing in place) — the editor's state for the frames on the dashboard (./in-place-context.tsx): what
 * is dragged and where it would land, whose "More" is open, and the section whose removal is being asked about. A
 * drop is Data's `moveTo` through `dropMove`; a refused one says its sentence on the part it was dropped on.
 */
import { useState } from 'react'

import { componentOf } from '@/lib/dashboards/document'
import { removePart } from '@/lib/dashboards/edit'
import { isSection } from '@/lib/dashboards/section-edit'
import type { FeedStates } from '@/lib/dashboards/types'

import type { DropMark, InPlace } from './in-place-context'
import { dropMove, type DropTarget } from './in-place-model'
import type { DashboardEditorState } from './use-dashboard-editor'

export interface InPlaceOptions {
  readonly editor: DashboardEditorState
  readonly feeds: FeedStates
  readonly onAskAuto: (partId: string) => void
  readonly onSayToAuto: (componentId: string) => void
}

export interface InPlaceState {
  readonly value: InPlace
  /** The section whose removal is being asked about, or null. */
  readonly removing: string | null
  readonly stopRemoving: () => void
}

function sameMark(left: DropMark | null, right: DropMark | null): boolean {
  if (left === null || right === null) return left === right
  return left.id === right.id && left.place === right.place && left.axis === right.axis
}

/** What is dragged, and where it would land. */
function useDragging(editor: DashboardEditorState) {
  const [dragging, setDragging] = useState<string | null>(null)
  const [mark, setMark] = useState<DropMark | null>(null)
  const endDrag = () => {
    setDragging(null)
    setMark(null)
  }
  const drop = (target: DropTarget) => {
    if (dragging !== null) editor.apply((doc) => dropMove(doc, dragging, target), target.id)
    endDrag()
  }
  return {
    dragging,
    mark,
    startDrag: (id: string) => {
      setDragging(id)
      setMark(null)
    },
    endDrag,
    markDrop: (next: DropMark | null) => setMark((last) => (sameMark(last, next) ? last : next)),
    unmark: (id: string) => setMark((last) => (last?.id === id ? null : last)),
    drop,
  }
}

export function useInPlaceState({ editor, feeds, onAskAuto, onSayToAuto }: InPlaceOptions): InPlaceState {
  const drag = useDragging(editor)
  const [more, setMore] = useState<string | null>(null)
  const [removing, setRemoving] = useState<string | null>(null)
  const { working, apply } = editor
  const remove = (id: string) => {
    const part = componentOf(working, id)
    setMore(null)
    if (part !== undefined && isSection(part)) setRemoving(id)
    else apply((doc) => removePart(doc, id), id)
  }
  const value: InPlace = {
    message: working,
    feeds,
    refused: editor.refused,
    apply,
    ...drag,
    startDrag: (id) => {
      setMore(null)
      drag.startDrag(id)
    },
    more,
    openMore: setMore,
    remove,
    onAskAuto,
    onSayToAuto,
  }
  return { value, removing, stopRemoving: () => setRemoving(null) }
}
