'use client'

/**
 * PRD-293 §4.5 — which of a section's cards are open. A section with many cards (Auto) starts with them closed;
 * a short one starts with them open. A card the section always keeps open is not listed here: it has no button.
 *
 * The state is what the person chose, on top of the start: a card added later starts as the others did. With a
 * `keptAs` name the choice is kept in this browser under it (PRD-315 1.10), so the section comes back as it was
 * left; without one it lasts as long as the section is drawn. A browser that refuses storage still folds
 * (`use-local-storage-state` keeps the value in memory).
 */
import { useMemo, useState } from 'react'
import useLocalStorageState from 'use-local-storage-state'

/** How a section's cards start. */
export type CardsStart = 'open' | 'closed'
/** The same start for every card, or a start per card (a card that needs a person's attention starts open). */
export type CardsStartOf = CardsStart | ((id: string) => CardsStart)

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

type Chosen = Readonly<Record<string, boolean>>

const NOTHING_CHOSEN: Chosen = Object.freeze({})

/** Where a page's open cards are kept in this browser. */
export const OPEN_CARDS_KEY_PREFIX = 'automatos-open-cards.'
/** Read when the choice is not kept; never written. */
const NOT_KEPT_KEY = `${OPEN_CARDS_KEY_PREFIX}none`

export function openCardsKey(keptAs: string): string {
  return `${OPEN_CARDS_KEY_PREFIX}${keptAs}`
}

/** What was kept, or nothing when it is not a record of cards. */
function readable(kept: unknown): Chosen {
  return kept !== null && typeof kept === 'object' && !Array.isArray(kept) ? (kept as Chosen) : NOTHING_CHOSEN
}

/** The choice so far, and how to change it: kept in this browser when it has a name to be kept as. */
function useChosen(keptAs: string | undefined): readonly [Chosen, (change: (previous: Chosen) => Chosen) => void] {
  const [kept, setKept] = useLocalStorageState<Chosen>(keptAs ? openCardsKey(keptAs) : NOT_KEPT_KEY)
  const [unkept, setUnkept] = useState<Chosen>(NOTHING_CHOSEN)
  return useMemo(() => {
    if (!keptAs) return [unkept, setUnkept] as const
    return [readable(kept), (change: (previous: Chosen) => Chosen) => setKept((previous) => change(readable(previous)))] as const
  }, [keptAs, kept, setKept, unkept])
}

/** Every listed card set one way, on top of what was chosen for cards not listed now. */
function allSet(previous: Chosen, ids: readonly string[], open: boolean): Chosen {
  return { ...previous, ...Object.fromEntries(ids.map((id) => [id, open] as const)) }
}

/**
 * @param ids     The cards that open and close; Open all and Close all act on these.
 * @param start   How they start, before the person chooses. A function given here must keep its identity.
 * @param keptAs  The page's name to keep the choice under in this browser, for example `settings.models`.
 */
export function useCardState(ids: readonly string[], start: CardsStartOf, keptAs?: string): CardState {
  const [chosen, change] = useChosen(keptAs)
  return useMemo(() => {
    const startsOpen = (id: string) => (typeof start === 'function' ? start(id) : start) === 'open'
    const isOpen = (id: string) => chosen[id] ?? startsOpen(id)
    const setOpen = (id: string, open: boolean) => change((previous) => ({ ...previous, [id]: open }))
    return {
      isOpen,
      setOpen,
      openAll: () => change((previous) => allSet(previous, ids, true)),
      closeAll: () => change((previous) => allSet(previous, ids, false)),
      bind: (id: string) => ({ open: isOpen(id), onOpenChange: (open: boolean) => setOpen(id, open) }),
    }
  }, [chosen, change, start, ids])
}
