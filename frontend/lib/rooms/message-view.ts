/**
 * PRD-289 Wave 1 (US-108) — what one room message shows: its author (name, and a person or an agent), time, text, and
 * the message it answers. A message whose parts are exactly `[{type: "removed"}]` (an erased person's, §5.11) is a
 * muted removed line with no author; a message with no author (`author: null`) is by a former member. A pending
 * message (the person's own, not yet saved, or an agent's reply being written) carries `pending`.
 *
 * PRD-289 Wave 2 (D14, US-205) — three kinds. A message with an `ask` is an ask between agents (`kind: 'ask'`), drawn
 * as one line: "Scout asked Ada", its state, and a reason when one is known. A saved message that is not a person's
 * and answers a message on the page that is an ask is that ask's answer (`kind: 'answer'`): "Ada answered Scout"
 * ("replied to" when the ask was refused or timed out). Everything else is an ordinary message (`kind: 'message'`,
 * `line: null`), as in Wave 1: a person's message, an agent's reply to a person, and a reply whose ask is not loaded.
 */
import { ANSWERED, ASKED, REPLIED_TO, UNANSWERED_STATES, askReason, askStateLabel } from './ask-copy'
import { FORMER_MEMBER, REMOVED_MESSAGE } from './constants'
import type { RoomAuthor, RoomMessage, RoomMessagePart } from './types'

export type AuthorKind = 'person' | 'agent' | 'former'

/** An ordinary message, an ask between agents, or the answer to one. */
export type MessageKind = 'message' | 'ask' | 'answer'

/** The one line an ask or its answer shows, ready to draw. */
export interface AskLineView {
  /** "Scout asked Ada", "Ada answered Scout". */
  readonly sentence: string
  /** The ask's state, on an ask's line; null on an answer's. */
  readonly state: string | null
  /** The state in words ("timed out"); null on an answer's line and for a state the page does not know. */
  readonly stateLabel: string | null
  /** Why a refused or timed-out ask ended, in plain words; null when there is no known reason. */
  readonly reason: string | null
  /** The ask is waiting for its answer. */
  readonly waiting: boolean
}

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
  readonly kind: MessageKind
  /** The line an ask or its answer shows; null on an ordinary message. */
  readonly line: AskLineView | null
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

function nameOf(author: Pick<RoomAuthor, 'name'> | null | undefined): string {
  return author?.name || FORMER_MEMBER
}

/** The line of a message that is an ask; null when it is not one. */
function askLine(message: ShownMessage): AskLineView | null {
  const ask = message.ask
  if (!ask) return null
  return {
    sentence: `${nameOf(message.author)} ${ASKED} ${nameOf(ask.to)}`,
    state: ask.state,
    stateLabel: askStateLabel(ask.state),
    reason: askReason(ask.state, ask.reason),
    waiting: ask.state === 'waiting',
  }
}

/**
 * The line of a saved message that answers an ask on the page; null otherwise. A person's message is never an answer
 * line, nor is a pending reply (the person's own stream), nor a reply whose ask is not loaded.
 */
function answerLine(message: ShownMessage, byId: ReadonlyMap<string, ShownMessage>): AskLineView | null {
  if (!message.replyTo || message.pending === true || message.author?.type === 'user') return null
  const asked = byId.get(message.replyTo)
  if (!asked?.ask) return null
  const verb = UNANSWERED_STATES.has(asked.ask.state) ? REPLIED_TO : ANSWERED
  return { sentence: `${nameOf(message.author)} ${verb} ${nameOf(asked.author)}`, state: null, stateLabel: null, reason: null, waiting: false }
}

function lineOf(message: ShownMessage, byId: ReadonlyMap<string, ShownMessage>): { kind: MessageKind; line: AskLineView | null } {
  const ask = askLine(message)
  if (ask) return { kind: 'ask', line: ask }
  const answer = answerLine(message, byId)
  return answer ? { kind: 'answer', line: answer } : { kind: 'message', line: null }
}

/** One message's view. `me` is the person's users.id, when known. */
export function toMessageView(
  message: ShownMessage,
  byId: ReadonlyMap<string, ShownMessage>,
  me: number | null,
): RoomMessageView {
  const base = { id: message.id, createdAt: message.createdAt, pending: message.pending === true }
  if (isRemoved(message.parts)) {
    return {
      ...base, removed: true, authorName: null, authorKind: null, mine: false, text: REMOVED_MESSAGE, replyTo: null, kind: 'message', line: null,
    }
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
    ...lineOf(message, byId),
  }
}

/** Every message's view, each reply-to resolved against the messages loaded. */
export function toMessageViews(messages: readonly ShownMessage[], me: number | null): readonly RoomMessageView[] {
  const byId = new Map(messages.map((message) => [message.id, message] as const))
  return messages.map((message) => toMessageView(message, byId, me))
}
