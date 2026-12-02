/**
 * PRD-289 Wave 1 (US-108) — the open room's messages as the page holds them: the pages loaded so far, merged by id
 * and kept oldest first. The newest page is asked again whenever the room changes (a room_changed event, the end of
 * a reply); the version just read replaces the one held (an erased message turns into its removed line), and messages
 * already held are never shown twice. Older pages come by `before` and `nextBefore` (the cursor of the oldest page
 * loaded, never of a newest-page refresh).
 */
import type { RoomMessage, RoomMessagesPage } from './types'

export interface RoomMessagesState {
  readonly messages: readonly RoomMessage[]
  /** Older messages remain on the server. */
  readonly hasMore: boolean
  /** The cursor for them. */
  readonly nextBefore: string | null
  /** The first page has arrived. */
  readonly loaded: boolean
}

export const EMPTY_MESSAGES: RoomMessagesState = Object.freeze({
  messages: Object.freeze([]) as readonly RoomMessage[],
  hasMore: false,
  nextBefore: null,
  loaded: false,
})

/** A message with no readable time sorts last, in the order the server gave. */
function timeOf(message: RoomMessage): number {
  const time = message.createdAt ? Date.parse(message.createdAt) : Number.NaN
  return Number.isNaN(time) ? Number.MAX_SAFE_INTEGER : time
}

/** `held` and `incoming` merged by id (incoming wins), oldest first; a tie keeps the order the server gave. */
export function mergeMessages(held: readonly RoomMessage[], incoming: readonly RoomMessage[]): readonly RoomMessage[] {
  const fresh = new Map(incoming.map((message) => [message.id, message] as const))
  const kept = held.filter((message) => !fresh.has(message.id))
  const merged = [...kept, ...incoming].map((message, order) => ({ message, order }))
  return merged
    .sort((a, b) => timeOf(a.message) - timeOf(b.message) || a.order - b.order)
    .map((entry) => entry.message)
}

/** The newest page read: merged in. Paging state is set only by the first page; a refresh leaves it. */
export function withNewestPage(state: RoomMessagesState, page: RoomMessagesPage): RoomMessagesState {
  const messages = mergeMessages(state.messages, page.messages)
  if (state.loaded) return { ...state, messages }
  return { messages, hasMore: page.hasMore, nextBefore: page.nextBefore, loaded: true }
}

/** An older page read: merged in, and its cursor becomes the next one. */
export function withOlderPage(state: RoomMessagesState, page: RoomMessagesPage): RoomMessagesState {
  return {
    messages: mergeMessages(page.messages, state.messages),
    hasMore: page.hasMore,
    nextBefore: page.nextBefore,
    loaded: true,
  }
}
