/**
 * PRD-291 US-307 (D24) — one agent's replies in rooms, as `GET /api/rooms/replies?agent_id=` lists them page by page
 * (`listAgentReplies`), newest first.
 */
import type { AgentRepliesPage, AgentReply } from '@/lib/rooms/api'
import { stripMarkdown } from '@/lib/strip-markdown'
import { eachOnce } from './use-agent-room-pages'

/** Every reply of the pages read so far, newest first, each once (a page boundary may repeat one). */
export function repliesOf(pages: readonly AgentRepliesPage[]): readonly AgentReply[] {
  return eachOnce(pages.flatMap((page) => page.replies))
}

/** The excerpt to show beside the room, or null when the reply carries none. */
export function replyExcerpt(reply: AgentReply): string | null {
  const excerpt = stripMarkdown(reply.excerpt)
  return excerpt ? excerpt : null
}
