/**
 * PRD-291 US-307 (D24) — one agent's replies in rooms, as `GET /api/rooms/replies?agent_id=` lists them page by page
 * (`listAgentReplies`), newest first.
 */
import type { AgentRepliesPage, AgentReply } from '@/lib/rooms/api'
import { toMessageView, type RoomMessageView } from '@/lib/rooms/message-view'
import type { RoomMessagePart } from '@/lib/rooms/types'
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

function hasRenderablePart(part: RoomMessagePart): boolean {
  if (part.type === 'text') return typeof part.text === 'string' && part.text.trim().length > 0
  if (part.type === 'reasoning') return Boolean(part.reasoning || part.text)
  if (part.type === 'narration') return Boolean(part.narration || part.text)
  return part.type === 'receipts' && Array.isArray(part.receipts)
}

/** Whether a reply carries content worth expanding inline (ignoring removed/picture-only rows). */
export function hasExpandableReply(reply: AgentReply): boolean {
  if (replyExcerpt(reply)) return true
  return Array.isArray(reply.parts) && reply.parts.some(hasRenderablePart)
}

/** Build the room message view for an expanded reply, falling back to excerpt when parts are absent. */
export function replyMessageView(reply: AgentReply): RoomMessageView {
  const parts: readonly RoomMessagePart[] = Array.isArray(reply.parts) && reply.parts.length > 0
    ? reply.parts
    : reply.excerpt
      ? [{ type: 'text', text: reply.excerpt }]
      : []
  return toMessageView({
    id: reply.id,
    role: 'assistant',
    author: null,
    mentions: [],
    replyTo: null,
    parts,
    createdAt: reply.createdAt,
  }, new Map(), null)
}
