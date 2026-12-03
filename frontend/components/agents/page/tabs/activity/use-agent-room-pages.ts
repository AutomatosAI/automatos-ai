'use client'

/**
 * PRD-291 §4.3 (D17), US-307 (D24) — one agent's pages from a rooms read that pages back by cursor: its asks
 * (`GET /api/rooms/asks`) and its replies (`GET /api/rooms/replies`), newest first. The next page is read from the
 * last page's `nextBefore` while it says `hasMore`. Each section using it is mounted only while the install has rooms
 * switched on (the tab decides): otherwise those routes answer 404, so the read is never sent.
 */
import { useInfiniteQuery } from '@tanstack/react-query'

import { roomsQueryKeys } from '@/hooks/use-rooms'

/** What every page of such a read carries besides its rows. */
export interface CursorPage {
  readonly hasMore: boolean
  readonly nextBefore: string | null
}

/** One agent's rooms read, by agent: `what` names the read (`asks`, `replies`). */
export function agentRoomPagesQueryKey(what: string, agentId: number) {
  return [...roomsQueryKeys.all, what, agentId] as const
}

/** The cursor of the page after this one, or undefined when there is none. */
export function nextRoomPageCursor(page: CursorPage): string | undefined {
  return page.hasMore && page.nextBefore ? page.nextBefore : undefined
}

/** Every row of the pages read so far, in order, each once (a page boundary may repeat one). */
export function eachOnce<T extends { readonly id: string }>(rows: readonly T[]): readonly T[] {
  const seen = new Set<string>()
  return rows.filter((row) => {
    if (seen.has(row.id)) return false
    seen.add(row.id)
    return true
  })
}

export function useAgentRoomPages<P extends CursorPage>(
  what: string,
  agentId: number,
  read: (agentId: number, before: string | null) => Promise<P>,
) {
  return useInfiniteQuery<P>({
    queryKey: agentRoomPagesQueryKey(what, agentId),
    queryFn: ({ pageParam }) => read(agentId, typeof pageParam === 'string' ? pageParam : null),
    getNextPageParam: nextRoomPageCursor,
    retry: false,
  })
}
