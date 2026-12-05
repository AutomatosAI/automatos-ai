'use client'

/**
 * PRD-293 §4.5 — what a save made at once says: "Saved" beside the control for a moment, or, under the row,
 * why it was not saved.
 */
import { Check } from 'lucide-react'

import { SAVED } from './parts-copy'
import type { InstantSave } from './use-instant-save'

/** "Saved", while the save's moment lasts. */
export function SavedWord({ save }: { readonly save: Pick<InstantSave, 'phase'> }) {
  if (save.phase !== 'saved') return null
  return (
    <span role="status" className="inline-flex items-center gap-1 text-xs text-foreground">
      <Check className="h-[13px] w-[13px] shrink-0 text-success" aria-hidden="true" />
      {SAVED}
    </span>
  )
}

/** Why the last save was not made. */
export function RefusedLine({ save }: { readonly save: Pick<InstantSave, 'refused'> }) {
  if (save.refused === null) return null
  return (
    <p role="alert" className="m-0 text-[12.5px] leading-normal text-destructive">
      {save.refused}
    </p>
  )
}
