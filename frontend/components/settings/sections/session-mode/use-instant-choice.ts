'use client'

/**
 * A choice that applies at once (PRD-293 §4.5): the one picked shows while its save is on its way, "Saved" for a
 * moment after, and when the save is refused the saved choice comes back and the reason is said.
 */
import { useEffect, useState } from 'react'

import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import type { InstantSave } from '@/components/settings/parts/use-instant-save'

export interface InstantChoice<T> {
  /** The choice to draw: the one on its way, else the saved one. */
  readonly shown: T | undefined
  readonly save: InstantSave
  choose(next: T): void
}

export function useInstantChoice<T>(saved: T | undefined, onSave: (next: T) => Promise<void>): InstantChoice<T> {
  const save = useInstantSave()
  const [chosen, setChosen] = useState<T | undefined>(undefined)
  useEffect(() => setChosen(undefined), [saved])
  const shown = chosen ?? saved
  const choose = (next: T) => {
    if (next === shown) return
    setChosen(next)
    void save.run(() => onSave(next)).then((made) => { if (!made) setChosen(undefined) })
  }
  return { shown, save, choose }
}
