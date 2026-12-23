'use client'

/**
 * PRD-315 1.15 — Session mode's cards that open and close, while session mode is on: the computers, connecting one,
 * the permission mode and the default folder. They start closed, each with a line that says its value, and come
 * back as they were left (PRD-315 1.10).
 *
 * One exception: with no computer paired, connecting one is what there is to do here, so that card starts open. It
 * is its own card in memory, so once a computer is paired the card is closed again.
 */
import { useMemo } from 'react'

import { useCardState } from '@/components/settings/parts/use-card-state'
import type { CardOpening, CardState, CardsStart } from '@/components/settings/parts/use-card-state'
import { isAnyPaired } from './session-mode-state'
import type { HostRow } from './session-mode-state'

const KEPT_AS = 'settings.session-mode'
const HOSTS_CARD = 'computers'
const CONNECT_CARD = 'connect'
const CONNECT_FIRST_CARD = 'connect:first'
const MODE_CARD = 'permission-mode'
const FOLDER_CARD = 'default-folder'

function startOf(cardId: string): CardsStart {
  return cardId === CONNECT_FIRST_CARD ? 'open' : 'closed'
}

export interface SessionCards {
  readonly all: CardState
  readonly hosts: CardOpening
  readonly connect: CardOpening
  readonly mode: CardOpening
  readonly folder: CardOpening
}

export function useSessionCards(hosts: readonly HostRow[]): SessionCards {
  const connectId = isAnyPaired(hosts) ? CONNECT_CARD : CONNECT_FIRST_CARD
  const ids = useMemo(() => [HOSTS_CARD, connectId, MODE_CARD, FOLDER_CARD], [connectId])
  const all = useCardState(ids, startOf, KEPT_AS)
  return {
    all,
    hosts: all.bind(HOSTS_CARD),
    connect: all.bind(connectId),
    mode: all.bind(MODE_CARD),
    folder: all.bind(FOLDER_CARD),
  }
}
