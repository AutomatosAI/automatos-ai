'use client'

/**
 * PRD-287 R16 — the key answer a form or dialog is showing the result of. `offer` keeps an answer that has
 * something to say (`hasFollowUp`) and answers true, so the caller shows `KeyFollowUp` instead of closing;
 * an answer with nothing to say is not kept, and the caller carries on as before. `clear` forgets it.
 */
import { useCallback, useState } from 'react'

import type { KeyFollowUpFields } from './agent-move-types'
import { hasFollowUp } from './key-follow-up-view'

export interface KeyFollowUpState<T extends KeyFollowUpFields> {
  shown: T | null
  offer: (answer: T) => boolean
  clear: () => void
}

export function useKeyFollowUp<T extends KeyFollowUpFields>(): KeyFollowUpState<T> {
  const [shown, setShown] = useState<T | null>(null)
  const offer = useCallback((answer: T) => {
    if (!hasFollowUp(answer)) return false
    setShown(answer)
    return true
  }, [])
  const clear = useCallback(() => setShown(null), [])
  return { shown, offer, clear }
}
