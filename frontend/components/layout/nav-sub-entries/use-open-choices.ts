'use client'

/**
 * PRD-291 §4.10 — the person's open or closed choices for a menu's groups, held by the menu.
 *
 * When the address moves, the entry holding the new page drops the person's choice, so it opens by
 * itself (model.ts `choicesAfterMove`). The adjustment is made while rendering, React's pattern for
 * state that follows a prop, so the first paint at a new address already shows the group open.
 */
import { useCallback, useState } from 'react'

import { choicesAfterMove, NO_CHOICES, withChoice, type OpenChoices } from './model'

interface ChoiceState {
  readonly choices: OpenChoices
  readonly pathname: string | null
}

export type SetGroupOpen = (entryId: string, open: boolean) => void

/** The choices for the menu at `pathname`, and a way to open or close one group. */
export function useOpenChoices(pathname: string | null, activeEntryId: string | null): readonly [OpenChoices, SetGroupOpen] {
  const [state, setState] = useState<ChoiceState>({ choices: NO_CHOICES, pathname })
  const moved = state.pathname !== pathname
  const choices = moved ? choicesAfterMove(state.choices, activeEntryId) : state.choices
  if (moved) setState({ choices, pathname })

  const setOpen = useCallback<SetGroupOpen>((entryId, open) => {
    setState((current) => ({ ...current, choices: withChoice(current.choices, entryId, open) }))
  }, [])

  return [choices, setOpen] as const
}
