'use client'

/**
 * PRD-300 §5.13 (US-215), D23 and D24 — the editor's state: a copy of the dashboard's document that the editor
 * changes, one of Data's pure edits at a time (lib/dashboards/edit.ts, section-edit.ts, tone-edit.ts, width-edit.ts).
 *
 * The copy starts as the document the editor was given laid out by width (`flattenRows`): a dashboard laid out in rows
 * is converted when it is edited, and that alone is not a change. Where a row had to stay, `kept` says why.
 *
 * An edit that is refused leaves the copy as it was and keeps its sentence, with the part it was made on, until the
 * next edit; each refusal is counted, so the same sentence said twice is shown twice.
 */
import { useState } from 'react'

import type { Edited } from '@/lib/dashboards/edit'
import type { PageMessage } from '@/lib/dashboards/types'
import { flattenRows } from '@/lib/dashboards/width-edit'

import { sameDocument } from './editor-model'

export type Edit = (message: PageMessage) => Edited

/** An edit that was refused: on which part (or place), its sentence, and its count. */
export interface Refusal {
  readonly at: string
  readonly sentence: string
  readonly count: number
}

export interface DashboardEditorState {
  /** The document as changed, not saved. */
  readonly working: PageMessage
  /** The sentence that says a row stayed as it was when the copy was laid out by width, or null. */
  readonly kept: string | null
  /** The last edit that was refused, or null. */
  readonly refused: Refusal | null
  /** Something was changed since the editor opened. */
  readonly changed: boolean
  /** Makes `edit` on the copy; `at` is the part (or place) it was made on, where a refusal is said. */
  readonly apply: (edit: Edit, at: string) => void
}

export function useDashboardEditor(base: PageMessage): DashboardEditorState {
  const [start] = useState<Edited>(() => flattenRows(base))
  const [working, setWorking] = useState<PageMessage>(start.message)
  const [refused, setRefused] = useState<Refusal | null>(null)
  const [refusals, setRefusals] = useState(0)
  const apply = (edit: Edit, at: string) => {
    const result = edit(working)
    const sentence = result.refused
    if (sentence === null) {
      setRefused(null)
      setWorking(result.message)
      return
    }
    setRefused({ at, sentence, count: refusals + 1 })
    setRefusals(refusals + 1)
  }
  return {
    working,
    kept: start.refused,
    refused,
    changed: !sameDocument(start.message, working),
    apply,
  }
}
