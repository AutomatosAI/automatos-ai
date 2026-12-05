'use client'

/**
 * PRD-293 US-410 — which of the icon groups' cards are open: the menu's and the platform things' start open,
 * the agent categories' and the skill domains' start closed; Open all and Close all act on all four.
 */
import { useMemo } from 'react'

import { useCardState } from '@/components/settings/parts/use-card-state'
import type { CardState } from '@/components/settings/parts/use-card-state'
import { ICON_GROUPS } from './copy'

const OPEN_AT_FIRST = ICON_GROUPS.filter((group) => group.startsOpen).map((group) => group.id)
const CLOSED_AT_FIRST = ICON_GROUPS.filter((group) => !group.startsOpen).map((group) => group.id)

export function useIconCards(): CardState {
  const opened = useCardState(OPEN_AT_FIRST, 'open')
  const closed = useCardState(CLOSED_AT_FIRST, 'closed')
  return useMemo<CardState>(() => {
    const stateOf = (id: string) => (OPEN_AT_FIRST.includes(id) ? opened : closed)
    return {
      isOpen: (id) => stateOf(id).isOpen(id),
      setOpen: (id, open) => stateOf(id).setOpen(id, open),
      openAll: () => { opened.openAll(); closed.openAll() },
      closeAll: () => { opened.closeAll(); closed.closeAll() },
      bind: (id) => stateOf(id).bind(id),
    }
  }, [opened, closed])
}
