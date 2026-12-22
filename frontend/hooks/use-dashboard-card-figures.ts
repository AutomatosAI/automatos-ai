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
 *
 * Only a press repeats a failed read, also when the card mounts again (switching chats and back, or the streamed reply
 * swapped for the saved message). With react-query 4.36, a query in the error state is fetched again in two ways a
 * remount reaches: on mount, unless `retryOnMount` is false; and when `enabled` turns true, since a query with no data
 * counts as stale. The card turns `enabled` on when it comes into view, so both are closed: `retryOnMount: false`, and
 * the query is not enabled while its cached state is a failure. "Try again" calls `refetch`, which reads whether the
 * query is enabled or not. Success follows the rule as it stands: fresh figures (inside `CARD_FIGURES_STALE_MS`) are not
 * read again on a remount; stale ones are read once when the card comes into view and `asked` says it may read.
 * A card off screen for `CARD_FIGURES_STALE_MS` has its cached answer, or its failure, dropped, so its next view reads
 * as a first view.
 */
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { CARD_FIGURES_STALE_MS } from '@/lib/dashboards/card-reads'
import type { DraftAnswer, PageMessage } from '@/lib/dashboards/types'
import { dashboardKeys, useDashboardsScope } from './use-dashboards'

/** A failed read is never repeated without the person asking: not by itself, and not on a remount. */
const NO_RETRY = false

/** The key a card's figures are kept under: its document, which the saved part fixes. */
export function cardKeyOf(document: PageMessage): string {
  return JSON.stringify(document)
}

export function useDashboardCardFigures(document: PageMessage, asked: boolean) {
  const { ws, on } = useDashboardsScope()
  const queryKey = dashboardKeys.card(ws, cardKeyOf(document))
  const failed = useQueryClient().getQueryState(queryKey)?.status === 'error'
  return useQuery<DraftAnswer>({
    queryKey,
    enabled: !!ws && on && asked && !failed,
    queryFn: () => apiClient.draftDashboard(document),
    retry: NO_RETRY,
    retryOnMount: NO_RETRY,
    staleTime: CARD_FIGURES_STALE_MS,
    cacheTime: CARD_FIGURES_STALE_MS,
    refetchInterval: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
}
