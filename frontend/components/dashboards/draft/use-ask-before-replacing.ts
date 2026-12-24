'use client'

/**
 * PRD-300 §5.13 — Data's store holds one draft for the workspace, and in memory only: an act that would replace a draft
 * held elsewhere asks first. Keep the draft changes nothing; Replace it goes on with the act. The question itself is
 * drawn by the screen (../chat-card/replace-held-dialog.tsx).
 */
import { useState } from 'react'

/** The question before a draft held elsewhere is replaced: open while an act waits on it. */
export interface Replacing {
  readonly open: boolean
  readonly keep: () => void
  readonly replace: () => void
}

/** Runs an act at once, or, while `elsewhere` (a draft another screen shows is held), once the person says Replace it. */
export function useAskBeforeReplacing(elsewhere: boolean) {
  const [pending, setPending] = useState<(() => void) | null>(null)
  const askFirst = (act: () => void) => (elsewhere ? setPending(() => act) : act())
  const replacing: Replacing = {
    open: pending !== null,
    keep: () => setPending(null),
    replace: () => {
      setPending(null)
      pending?.()
    },
  }
  return { askFirst, replacing }
}
