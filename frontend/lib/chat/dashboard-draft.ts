/**
 * PRD-300 §5.13 (US-213) — a dashboard Auto drafted in an ordinary chat. The draft tool puts
 * `{dashboard_draft: {title, described_as, document, dashboard_id}}` on the turn's `tool-data` frame; useChat forwards
 * the frame to its data callback, and the draft, read by Data's parser, goes on the reply being streamed as its
 * `dashboardDraft` (as the receipts do: ./receipts.ts), so the reply can offer it as a card. A frame that is not a
 * draft, or one that cannot be read, sets nothing. The draft holds the layout and where each tile reads from, never a
 * figure. Nothing here mutates what it reads.
 */
import { parseDashboardDraft } from '@/lib/dashboards/parse'
import type { DashboardDraft } from '@/lib/dashboards/types'
import { recordOf } from '@/lib/proactive/wire'
import type { ChatMessage } from '@/types'

/** The draft a forwarded `tool-data` part carries, or undefined for any other part. */
export function liveDashboardDraftFromToolData(part: unknown): DashboardDraft | undefined {
  const forwarded = recordOf(part)
  if (forwarded?.type !== 'tool-data') return undefined
  return parseDashboardDraft(forwarded.data) ?? undefined
}

/** `messages` with the draft on the reply being streamed (the last assistant message). Never mutates. */
export function withDashboardDraftOnTheReply(messages: ChatMessage[], draft: DashboardDraft): ChatMessage[] {
  const at = messages.map((message) => message.role).lastIndexOf('assistant')
  return at < 0 ? messages : messages.map((message, index) => (index === at ? { ...message, dashboardDraft: draft } : message))
}
