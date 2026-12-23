'use client'

/**
 * PRD-315 6.5 — which of the Model tab's cards are open, remembered in this browser. They start closed. The
 * session tools start open when they hold a warning, and stay so while the tab is drawn: ticking the box that
 * answers the warning must not close the card under the person's hand.
 */
import { useCallback, useState } from 'react'

import { useCardState, type CardState, type CardsStart } from '@/components/shared/fold/use-card-state'
import { CARDS_OF, SESSION_TOOLS_CARD } from './model-cards'
import type { ModelTabShape } from './model-tab-model'

/** The name their state is kept under in this browser. */
export const MODEL_CARDS_KEPT_AS = 'agent.model'

export function useModelCards(shape: ModelTabShape, warns: boolean): CardState {
  const [warned, setWarned] = useState(warns)
  if (warns && !warned) setWarned(true)
  const start = useCallback((id: string): CardsStart => (warned && id === SESSION_TOOLS_CARD ? 'open' : 'closed'), [warned])
  return useCardState(CARDS_OF[shape], start, MODEL_CARDS_KEPT_AS)
}
