/**
 * PRD-289 Wave 1 (US-108) — what one room message shows: its author (name, and a person or an agent), time, text, and
 * the message it answers. A message whose parts are exactly `[{type: "removed"}]` (an erased person's, §5.11) is a
 * muted removed line with no author; a message with no author (`author: null`) is by a former member. A pending
 * message (the person's own, not yet saved, or an agent's reply being written) carries `pending`.
 */
import { FORMER_MEMBER, REMOVED_MESSAGE } from './constants'
import type { RoomMessage, RoomMessagePart } from './types'

export type AuthorKind = 'person' | 'agent' | 'former'

export interface ReplyView {
  readonly id: string
  /** The answered message's author, when it is loaded; null otherwise. */
  readonly authorName: string | null
  /** Its text, cut short, when it is loaded. */
  readonly preview: string | null
}

export interface RoomMessageView {
  readonly id: string
  readonly removed: boolean
  /** Null on a removed message. */
  readonly authorName: string | null
  readonly authorKind: AuthorKind | null
  readonly mine: boolean
  readonly text: string
  readonly createdAt: string | null
  readonly replyTo: ReplyView | null
  readonly pending: boolean
}

/** A message as the list holds it: saved, or pending on this page. */
export type ShownMessage = RoomMessage & { readonly pending?: boolean }

const REMOVED_PART = 'removed'
const TEXT_PART = 'text'
const PART_JOINER = '\n\n'
export const REPLY_PREVIEW_MAX = 80
const ELLIPSIS = '…'

/** Exactly one part, of type `removed`. */
export function isRemoved(parts: readonly RoomMessagePart[]): boolean {
  return parts.length === 1 && parts[0]?.type === REMOVED_PART
}

/** The text of the message's text parts. */
export function messageText(parts: readonly RoomMessagePart[]): string {
  return parts
    .filter((part) => part.type === TEXT_PART && typeof part.text === 'string' && part.text)
    .map((part) => part.text as string)
    .join(PART_JOINER)
}

function cut(text: string, limit: number): string {
  const flat = text.replace(/\s+/g, ' ').trim()
  return flat.length <= limit ? flat : `${flat.slice(0, limit - 1)}${ELLIPSIS}`
}

function replyView(replyTo: string | null, byId: ReadonlyMap<string, ShownMessage>): ReplyView | null {
  if (!replyTo) return null
  const answered = byId.get(replyTo)
  if (!answered) return { id: replyTo, authorName: null, preview: null }
  if (isRemoved(answered.parts)) return { id: replyTo, authorName: null, preview: REMOVED_MESSAGE }
  return { id: replyTo, authorName: answered.author?.name ?? FORMER_MEMBER, preview: cut(messageText(answered.parts), REPLY_PREVIEW_MAX) }
}

function authorOf(message: ShownMessage): { name: string; kind: AuthorKind } {
  if (!message.author) return { name: FORMER_MEMBER, kind: 'former' }
  return { name: message.author.name, kind: message.author.type === 'agent' ? 'agent' : 'person' }
}

/** One message's view. `me` is the person's users.id, when known. */
export function toMessageView(
  message: ShownMessage,
  byId: ReadonlyMap<string, ShownMessage>,
  me: number | null,
): RoomMessageView {
  const base = { id: message.id, createdAt: message.createdAt, pending: message.pending === true }
  if (isRemoved(message.parts)) {
    return { ...base, removed: true, authorName: null, authorKind: null, mine: false, text: REMOVED_MESSAGE, replyTo: null }
  }
  const author = authorOf(message)
  const mine = me !== null && message.author?.type === 'user' && message.author.id === me
  return {
    ...base,
    removed: false,
    authorName: author.name,
    authorKind: author.kind,
    mine,
    text: messageText(message.parts),
    replyTo: replyView(message.replyTo, byId),
  }
}

/** Every message's view, each reply-to resolved against the messages loaded. */
export function toMessageViews(messages: readonly ShownMessage[], me: number | null): readonly RoomMessageView[] {
  const byId = new Map(messages.map((message) => [message.id, message] as const))
  return messages.map((message) => toMessageView(message, byId, me))
}
