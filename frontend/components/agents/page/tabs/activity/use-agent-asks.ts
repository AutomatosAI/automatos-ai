'use client'

/**
 * PRD-291 §4.3 (D17) — one agent's asks, page by page (`listAgentAsks`, `GET /api/rooms/asks?agent_id=`), newest
 * first, through the paging every rooms read of the Activity tab shares (`use-agent-room-pages.ts`). Mounted only
 * while the install has rooms switched on (the tab decides): otherwise the route answers 404, so the read is never sent.
 */
import { listAgentAsks } from '@/lib/rooms/api'
import type { AgentAsksPage } from '@/lib/rooms/types'
import { agentRoomPagesQueryKey, nextRoomPageCursor, useAgentRoomPages } from './use-agent-room-pages'

const ASKS_READ = 'asks'

export function agentAsksQueryKey(agentId: number) {
  return agentRoomPagesQueryKey(ASKS_READ, agentId)
}

/** The cursor of the page after this one, or undefined when there is none. */
export function nextAsksCursor(page: AgentAsksPage): string | undefined {
  return nextRoomPageCursor(page)
}

export function useAgentAsks(agentId: number) {
  return useAgentRoomPages<AgentAsksPage>(ASKS_READ, agentId, listAgentAsks)
}
