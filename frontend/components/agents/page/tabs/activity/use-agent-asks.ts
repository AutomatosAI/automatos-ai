'use client'

/**
 * PRD-290 §4.3 (D17) — one agent's asks, page by page (`listAgentAsks`, `GET /api/rooms/asks?agent_id=`), newest
 * first; the next page is read from the last page's `nextBefore` while it says `hasMore`. Mounted only while the
 * install has rooms switched on (the tab decides): otherwise the route answers 404, so the read is never sent.
 */
import { useInfiniteQuery } from '@tanstack/react-query'

import { roomsQueryKeys } from '@/hooks/use-rooms'
import { listAgentAsks } from '@/lib/rooms/api'
import type { AgentAsksPage } from '@/lib/rooms/types'

export function agentAsksQueryKey(agentId: number) {
  return [...roomsQueryKeys.all, 'asks', agentId] as const
}

/** The cursor of the page after this one, or undefined when there is none. */
export function nextAsksCursor(page: AgentAsksPage): string | undefined {
  return page.hasMore && page.nextBefore ? page.nextBefore : undefined
}

export function useAgentAsks(agentId: number) {
  return useInfiniteQuery<AgentAsksPage>({
    queryKey: agentAsksQueryKey(agentId),
    queryFn: ({ pageParam }) => listAgentAsks(agentId, typeof pageParam === 'string' ? pageParam : null),
    getNextPageParam: nextAsksCursor,
    retry: false,
  })
}
