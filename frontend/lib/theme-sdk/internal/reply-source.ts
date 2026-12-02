/**
 * Theme SDK 1.6.0 — the core message behind each message the SDK's chat area hands a theme, for `cards.ReplyExtras`
 * (host-cards/reply-extras.tsx).
 *
 * `hostMessage` (chat-view.ts) copies each core message into a frozen, theme-neutral `HostChatMessage`, which carries
 * no raw part. ReplyExtras draws the host's own cards for what the reply carries, so it needs the core message, its
 * chat and whether the chat is read-only. They are kept here, in a module-private WeakMap keyed by the frozen copy
 * itself: a theme can hold the copy and pass it back, and can neither read what is kept nor forge an entry (a plain
 * object shaped like a message, or a copy of a real one, is another object, so nothing is kept for it). An entry goes
 * once its copy is no longer held.
 */
import type { ChatMessage } from '@/types'

import type { HostChatMessage } from '../chat'

/** What the SDK keeps for a message it handed out. */
export interface ReplySource {
  readonly message: ChatMessage
  /** The conversation it belongs to ('' for a new chat the backend has not named yet). */
  readonly chatId: string
  /** The chat on screen is read-only: no connect card and no chips, as in Studio. */
  readonly readOnly: boolean
}

const SOURCES = new WeakMap<object, ReplySource>()

/** Keeps `source` for `copy`, the frozen message a theme gets, and hands the copy back. */
export function keptWithSource(copy: HostChatMessage, source: ReplySource): HostChatMessage {
  SOURCES.set(copy, Object.freeze({ ...source }))
  return copy
}

/** What the SDK kept for a message it handed out; null for anything else (a forgery, a copy, a value of another kind). */
export function replySourceOf(value: unknown): ReplySource | null {
  if (typeof value !== 'object' || value === null) return null
  return SOURCES.get(value) ?? null
}
