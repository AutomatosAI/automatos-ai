'use client'

/**
 * PRD-291 US-307 (D24) — one agent's replies in rooms, page by page (`listAgentReplies`, `GET /api/rooms/replies`),
 * newest first, through the paging the asks read shares (`use-agent-room-pages.ts`). Mounted only while the install
 * has rooms switched on (the tab decides): otherwise the route answers 404, so the read is never sent.
 */
import { listAgentReplies, type AgentRepliesPage } from '@/lib/rooms/api'
import { useAgentRoomPages } from './use-agent-room-pages'

const REPLIES_READ = 'replies'

export function useAgentReplies(agentId: number) {
  return useAgentRoomPages<AgentRepliesPage>(REPLIES_READ, agentId, listAgentReplies)
}
