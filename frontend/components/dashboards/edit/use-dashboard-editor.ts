'use client'

/**
 * PRD-300 §5.13 (US-215) — the editor's state: a copy of the dashboard's document that the editor changes, one of
 * Data's pure edits at a time (lib/dashboards/edit.ts), and the part that is open (outlined on the page as
 * selected). An edit that is refused leaves the copy as it was and keeps its sentence until the next edit.
 */
import { useState } from 'react'

import type { Edited } from '@/lib/dashboards/edit'
import type { PageMessage } from '@/lib/dashboards/types'

import { sameDocument } from './editor-model'

export type Edit = (message: PageMessage) => Edited

export interface DashboardEditorState {
  /** The document as changed, not saved. */
  readonly working: PageMessage
  /** The part open in the list, outlined on the page; or none. */
  readonly selected: string | null
  /** The sentence of the last edit that was refused, or null. */
  readonly refused: string | null
  /** Something was changed since the editor opened. */
  readonly changed: boolean
  readonly apply: (edit: Edit) => void
  /** Opens a part (closing any other); the open part again closes it. */
  readonly toggle: (id: string) => void
  /** Opens a part, from the tile's own menu on the page. */
  readonly select: (id: string) => void
}

export function useDashboardEditor(base: PageMessage): DashboardEditorState {
  const [working, setWorking] = useState<PageMessage>(base)
  const [selected, setSelected] = useState<string | null>(null)
  const [refused, setRefused] = useState<string | null>(null)
  const apply = (edit: Edit) => {
    const result = edit(working)
    setRefused(result.refused)
    if (result.refused === null) setWorking(result.message)
  }
  return {
    working,
    selected,
    refused,
    changed: !sameDocument(base, working),
    apply,
    toggle: (id) => setSelected((open) => (open === id ? null : id)),
    select: setSelected,
  }
}
