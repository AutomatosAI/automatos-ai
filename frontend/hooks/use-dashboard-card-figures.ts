/**
 * PRD-300 (owner's decision of 13 Dec 2026) — the figures of a dashboard tile in the chat, read through the draft route
 * (`POST /api/dashboards/draft`): the server checks the card's document again, in full, then reads its feed, and stores
 * nothing. A query of its own, under the card's key (`dashboardKeys.card`), never the draft screens' shared key, so a
 * card never writes what a draft screen shows.
 *
 * It asks only once `asked` is true (lib/dashboards/card-reads.ts says when), keeps an answer `CARD_FIGURES_STALE_MS`,
 * and never asks again on a timer, on focus or on reconnecting. A failed read is not asked again by itself: each read
 * of a connected app is a trial the workspace's hourly budget counts, so the card offers to try again. Asked only by a
 * manager while the install has dashboards on: the card checks that before it mounts this.
 */
import { useQuery } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { CARD_FIGURES_STALE_MS } from '@/lib/dashboards/card-reads'
import type { DraftAnswer, PageMessage } from '@/lib/dashboards/types'
import { dashboardKeys, useDashboardsScope } from './use-dashboards'

/** A failed read is never repeated without the person asking. */
const NO_RETRY = false

/** The key a card's figures are kept under: its document, which the saved part fixes. */
export function cardKeyOf(document: PageMessage): string {
  return JSON.stringify(document)
}

export function useDashboardCardFigures(document: PageMessage, asked: boolean) {
  const { ws, on } = useDashboardsScope()
  return useQuery<DraftAnswer>({
    queryKey: dashboardKeys.card(ws, cardKeyOf(document)),
    enabled: !!ws && on && asked,
    queryFn: () => apiClient.draftDashboard(document),
    retry: NO_RETRY,
    staleTime: CARD_FIGURES_STALE_MS,
    refetchInterval: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
}
