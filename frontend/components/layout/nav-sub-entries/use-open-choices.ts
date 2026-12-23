'use client'

/**
 * PRD-291 §4.10 — the person's open or closed choices for a menu's groups, held by the menu.
 *
 * A choice holds while the person moves between one entry's own pages. When the active entry changes (the address
 * moves to another entry's pages), the entry now holding the page drops the person's choice, so it opens by itself
 * (model.ts `choicesOnEntryChange`). The adjustment is made while rendering, React's pattern for state that follows a
 * prop, so the first paint at a new address already shows the group open.
 */
import { useCallback, useState } from 'react'

import { choicesOnEntryChange, NO_CHOICES, withChoice, type OpenChoices } from './model'

interface ChoiceState {
  readonly choices: OpenChoices
  readonly activeEntryId: string | null
}

export type SetGroupOpen = (entryId: string, open: boolean) => void

/** The choices for the menu whose active entry is `activeEntryId`, and a way to open or close one group. */
export function useOpenChoices(activeEntryId: string | null): readonly [OpenChoices, SetGroupOpen] {
  const [state, setState] = useState<ChoiceState>({ choices: NO_CHOICES, activeEntryId })
  const entryChanged = state.activeEntryId !== activeEntryId
  const choices = entryChanged ? choicesOnEntryChange(state.choices, activeEntryId) : state.choices
  if (entryChanged) setState({ choices, activeEntryId })

  const setOpen = useCallback<SetGroupOpen>((entryId, open) => {
    setState((current) => ({ ...current, choices: withChoice(current.choices, entryId, open) }))
  }, [])

  return [choices, setOpen] as const
}
