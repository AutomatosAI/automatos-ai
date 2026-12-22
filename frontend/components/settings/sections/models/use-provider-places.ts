'use client'

/**
 * PRD-315 1.2 — which providers are the workspace's own and which sit under Add a provider, and when one moves.
 *
 * A saved or removed key can move a provider from one list to the other, and a moved card is drawn afresh. So a card
 * the person is looking at keeps its place while it is open, and one holding something typed keeps it whether it is
 * open or not: what a save answered, and what was typed, stay on screen. It moves when it is closed. Before the
 * model list has answered nothing is held, since who can be called is not known yet.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { FOLD_BODY_ATTRIBUTE } from '@/components/settings/parts/open-folds'
import type { CardOpening, CardState } from '@/components/settings/parts/use-card-state'
import { canonicalProvider } from '@/lib/api/model-policy'
import { providerBlockAnchor } from '@/lib/settings/models-links'
import { ADD_PROVIDER_CARD, providerCardId } from './models-cards'
import { isYours } from './provider-facts'
import type { ProviderView } from './provider-facts'

/** Provider → it is one of the workspace's own. */
type Places = Readonly<Record<string, boolean>>

interface Kept {
  /** The model list had answered when these were worked out. */
  readonly settled: boolean
  readonly places: Places
}

export interface ProviderPlacesInput {
  readonly views: readonly ProviderView[]
  readonly lockedProvider: string | null
  /** The model list has answered, or failed. */
  readonly settled: boolean
  readonly cards: CardState
  /** The providers whose card holds something typed and not saved. */
  readonly unsaved: readonly string[]
}

export interface ProviderPlaces {
  readonly yours: readonly ProviderView[]
  readonly rest: readonly ProviderView[]
}

function placesNow({ views, lockedProvider, cards, unsaved }: ProviderPlacesInput, kept: Kept): Places {
  const inSight = (slug: string, own: boolean) => cards.isOpen(providerCardId(slug)) && (own || cards.isOpen(ADD_PROVIDER_CARD))
  return Object.fromEntries(views.map((view) => {
    const slug = view.provider.value
    const was = kept.places[slug]
    const stays = was !== undefined && (unsaved.includes(slug) || (kept.settled && inSight(slug, was)))
    return [slug, stays ? was : isYours(view, lockedProvider)] as const
  }))
}

function samePlaces(one: Places, other: Places): boolean {
  const slugs = Object.keys(one)
  return slugs.length === Object.keys(other).length && slugs.every((slug) => one[slug] === other[slug])
}

const NOTHING_KEPT: Kept = { settled: false, places: {} }

export function useProviderPlaces(input: ProviderPlacesInput): ProviderPlaces {
  const [kept, setKept] = useState<Kept>(NOTHING_KEPT)
  const places = placesNow(input, kept)
  if (kept.settled !== input.settled || !samePlaces(kept.places, places)) setKept({ settled: input.settled, places })
  return {
    yours: input.views.filter((view) => places[view.provider.value]),
    rest: input.views.filter((view) => !places[view.provider.value]),
  }
}

/** The header of the provider's card, or of the closed card it now sits in. */
function headerOf(provider: string): HTMLElement | null {
  const card = document.getElementById(providerBlockAnchor(canonicalProvider(provider)))
  const around = card?.closest(`[${FOLD_BODY_ATTRIBUTE}][hidden]`)?.closest('section') ?? card
  return around?.querySelector('button') ?? null
}

/**
 * A provider's `open` and `onOpenChange`. Closing a card can move it, which takes the keyboard's place on the page
 * away with it; then the focus goes to the card's header where it is now.
 */
export function useProviderOpening(cards: CardState): (provider: string) => CardOpening {
  const closed = useRef<string | null>(null)
  useEffect(() => {
    const provider = closed.current
    closed.current = null
    if (provider !== null && document.activeElement === document.body) headerOf(provider)?.focus()
  })
  return useCallback((provider: string) => {
    const own = cards.bind(providerCardId(provider))
    return {
      open: own.open,
      onOpenChange: (open: boolean) => {
        closed.current = open ? null : provider
        own.onOpenChange(open)
      },
    }
  }, [cards])
}
