'use client'

/**
 * PRD-293 §4.5 — which of a section's cards are open. A section with many cards (Auto) starts with them closed;
 * a short one starts with them open. A card the section always keeps open is not listed here: it has no button.
 *
 * The state is what the person chose, on top of the start: a card added later starts as the others did.
 */
import { useMemo, useState } from 'react'

/** How a section's cards start. */
export type CardsStart = 'open' | 'closed'

/** What `SettingsCard` takes to open and close. */
export interface CardOpening {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
}

export interface CardState {
  isOpen(id: string): boolean
  setOpen(id: string, open: boolean): void
  /** Every listed card. */
  openAll(): void
  closeAll(): void
  /** The card's `open` and `onOpenChange`, to spread on it. */
  bind(id: string): CardOpening
}

type Chosen = ReadonlyMap<string, boolean>

/** A new map with every listed card set one way. */
function allSet(ids: readonly string[], open: boolean): Chosen {
  return new Map(ids.map((id) => [id, open] as const))
}

export function useCardState(ids: readonly string[], start: CardsStart): CardState {
  const [chosen, setChosen] = useState<Chosen>(() => new Map())
  const startsOpen = start === 'open'
  return useMemo(() => {
    const isOpen = (id: string) => chosen.get(id) ?? startsOpen
    const setOpen = (id: string, open: boolean) => {
      setChosen((previous) => new Map([...previous, [id, open] as const]))
    }
    return {
      isOpen,
      setOpen,
      openAll: () => setChosen(allSet(ids, true)),
      closeAll: () => setChosen(allSet(ids, false)),
      bind: (id: string) => ({ open: isOpen(id), onOpenChange: (open: boolean) => setOpen(id, open) }),
    }
  }, [chosen, startsOpen, ids])
}
