/**
 * PRD-289 Wave 1 (US-108, §5.7) — the person's own message and the agents' replies shown before they are saved.
 *
 * The saved rows are the truth. A pending message shows only until its saved row is among the messages held, so a
 * room_changed refetch that brings the saved rows in while a reply still streams never shows it twice:
 * - the person's own message is saved when a held message has its id (the stream's header, or the 201 answer), or,
 *   before the id is known, when a message by the person with the same text is held that was not held when it was sent
 *   (so the same words sent twice never hide the second);
 * - an agent's reply is saved when a held message is by that agent and answers the same message.
 * When the post ends, the page asks for the newest messages again and then drops every pending one.
 */
import type { RoomTurn } from './post-message'
import { messageText, type ShownMessage } from './message-view'
import type { RoomMessage } from './types'

export interface PendingOwn {
  readonly key: string
  readonly text: string
  /** The saved message's id, once the answer names it. */
  readonly savedId: string | null
  readonly sentAt: string
  readonly replyTo: string | null
  /** The saved messages held when it was sent: none of them can be its saved row. */
  readonly heldIds: readonly string[]
}

export const PENDING_PREFIX = 'pending:'

function ownIsSaved(own: PendingOwn, saved: readonly RoomMessage[], me: number | null): boolean {
  if (own.savedId) return saved.some((message) => message.id === own.savedId)
  if (me === null) return false
  return saved.some((message) => (
    !own.heldIds.includes(message.id)
    && message.author?.type === 'user'
    && message.author.id === me
    && messageText(message.parts) === own.text
  ))
}

function replyIsSaved(turn: RoomTurn, saved: readonly RoomMessage[]): boolean {
  return saved.some((message) => (
    message.author?.type === 'agent'
    && message.author.id === turn.agentId
    && turn.replyTo !== null
    && message.replyTo === turn.replyTo
  ))
}

function ownMessage(own: PendingOwn, me: number | null, myName: string): ShownMessage {
  return {
    id: own.savedId ?? `${PENDING_PREFIX}${own.key}`,
    role: 'user',
    author: me === null ? { type: 'user', id: 0, name: myName } : { type: 'user', id: me, name: myName },
    mentions: [],
    replyTo: own.replyTo,
    parts: [{ type: 'text', text: own.text }],
    createdAt: own.sentAt,
    pending: true,
  }
}

function replyMessage(turn: RoomTurn, index: number, sentAt: string): ShownMessage {
  const parts: ShownMessage['parts'][number][] = []
  if (turn.reasoning) parts.push({ type: 'reasoning', reasoning: turn.reasoning })
  if (turn.progress && turn.progress.length > 0) {
    parts.push({ type: 'narration', narration: turn.progress.join('\n\n') })
  }
  if (turn.receipts !== undefined) parts.push({ type: 'receipts', receipts: turn.receipts })
  if (turn.text) parts.push({ type: 'text', text: turn.text })
  return {
    id: `${PENDING_PREFIX}reply:${index}:${turn.agentId}`,
    role: 'assistant',
    author: { type: 'agent', id: turn.agentId, name: turn.agentName || 'Agent' },
    mentions: [],
    replyTo: turn.replyTo,
    parts,
    createdAt: sentAt,
    pending: true,
    ...(turn.receiptsAbove ? { receiptsAbove: turn.receiptsAbove } : {}),
  }
}

export interface PendingInput {
  readonly saved: readonly RoomMessage[]
  readonly own: PendingOwn | null
  readonly turns: readonly RoomTurn[]
  /** The person's users.id, when known, and the name their own pending message shows. */
  readonly me: number | null
  readonly myName: string
}

/** The messages to show: the saved ones, then each pending one whose saved row is not held yet. */
export function withPending({ saved, own, turns, me, myName }: PendingInput): readonly ShownMessage[] {
  const shownOwn = own && !ownIsSaved(own, saved, me) ? [ownMessage(own, me, myName)] : []
  const sentAt = own?.sentAt ?? new Date().toISOString()
  const shownReplies = turns
    .map((turn, index) => ({ turn, index }))
    .filter(({ turn }) => !replyIsSaved(turn, saved))
    .map(({ turn, index }) => replyMessage(turn, index, sentAt))
  return [...saved, ...shownOwn, ...shownReplies]
}
