/**
 * PRD-261 A-11b — the SDK chat area's copies (lib/theme-sdk/chat.ts): the host's chat controller
 * (lib/chat-controller) read into the frozen, theme-neutral shapes chat.ts declares. Pure, apart
 * from the bound answered/closed callbacks of an approval card. A message's raw parts never reach a
 * theme: `knownParts` (SDK 1.4.0) is their checked copy, the types a theme can read only (message-parts.ts).
 *
 * A conversation handed to a theme carries the controller's own view and the `adopt` callback under
 * a module-private symbol, so only a conversation the SDK handed out opens a stream: a theme can
 * read `key`, `chatId` and `title`, and cannot forge the rest.
 *
 * SDK 1.6.0: each message handed to a theme has its core message and its chat kept beside it, out of the theme's reach
 * (reply-source.ts), so `cards.ReplyExtras` draws the host's cards from the real message and a forged one draws nothing.
 *
 * The conversation is copied again on every chunk of a reply. A message that did not change keeps its copy, the same
 * object, so a theme can skip drawing it again.
 */
import type { ChatApprovals, ChatControllerView, ChatConversationView } from '@/lib/chat-controller/view-model'
import type { FiledApproval } from '@/lib/chat/approvals'
import { type DeliverableRef, deliverablesFromReceipts } from '@/lib/chat/deliverables'
import {
  activityLines,
  chatTitle,
  latestReply,
  messageText,
  provenanceOf,
  savedTurnError,
  taskCardsOf,
} from '@/lib/chat/message-text'
import { receiptsOf } from '@/lib/chat/receipts'
import type { Chat, ChatMessage, ToolCall } from '@/types'

import type { HostChatApproval, HostChatConversation, HostChatMessage, HostChatSummary, HostToolCall } from '../chat'
import { hostParts } from './message-parts'
import { keptWithSource } from './reply-source'

/** What the SDK keeps on a conversation it handed out. */
export interface OpenedConversation {
  readonly view: ChatConversationView
  /** The backend named this new chat: the screen keeps it. */
  readonly adopt: (chatId: string) => void
}

/** The messages as a theme draws them, and the conversation's title. */
export interface HostMessages {
  readonly title: string
  readonly list: readonly HostChatMessage[]
}

/** What the copies read off the controller's view model. */
export type ControllerReading = Pick<ChatControllerView, 'messages' | 'streaming' | 'isStopped' | 'deliverablesOf' | 'approvals'>

const OPENED: unique symbol = Symbol('automatos.theme-sdk.chat.opened')
const NO_LINES: readonly string[] = Object.freeze([])

type WithOpened = HostChatConversation & { readonly [OPENED]?: OpenedConversation }

/** The conversation a theme holds, with the controller's view and `adopt` out of its reach. */
export function hostConversation(view: ChatConversationView, adopt: (chatId: string) => void): HostChatConversation {
  const conversation = { key: view.key, chatId: view.chatId, title: view.title }
  Object.defineProperty(conversation, OPENED, { value: Object.freeze({ view, adopt }), enumerable: false })
  return Object.freeze(conversation)
}

/** What the SDK kept on a conversation it handed out; null for anything else (no argument, options, a forgery). */
export function openedConversationOf(value: unknown): OpenedConversation | null {
  if (typeof value !== 'object' || value === null) return null
  return (value as WithOpened)[OPENED] ?? null
}

/** Something shaped like a conversation (it has a `key`) that the SDK did not hand out. */
export function isForgedConversation(value: unknown): boolean {
  return typeof value === 'object' && value !== null && 'key' in value && openedConversationOf(value) === null
}

/** An approval card as a theme places it: its data for the host's card, and its two outcomes bound. */
export function hostApproval(card: FiledApproval, chatId: string, approvals: ChatApprovals): HostChatApproval {
  const { key } = card
  return Object.freeze({
    key,
    kind: card.kind,
    replyId: card.replyId,
    status: card.status,
    filedAt: card.filedAt,
    chatId,
    data: card.data,
    answered: () => approvals.answered(key),
    closed: () => approvals.closed(key),
  })
}

function hostError(message: ChatMessage): HostChatMessage['error'] {
  const { error } = message
  return error ? Object.freeze({ message: error.message, code: error.code ?? null }) : null
}

function hostToolCall(call: ToolCall): HostToolCall {
  const { toolCallId, toolName, state, input, error, durationMs, summary } = call
  return Object.freeze({
    toolCallId,
    toolName,
    state,
    input,
    error,
    durationMs,
    summary,
    skipped: call.skipped === true,
    waiting: call.waiting === true,
  })
}

/** What a reply carries beyond its words and cards: its tool calls, who wrote it, a saved failure, a cap, its reasoning. */
type ReplyDetails = Pick<
  HostChatMessage,
  'toolCalls' | 'provenance' | 'savedError' | 'limitReached' | 'reasoningChars' | 'withdrawOffer' | 'linkedDeliverables'
>

function hostWithdrawOffer(offer: ChatMessage['withdrawOffer']): HostChatMessage['withdrawOffer'] {
  if (!offer) return null
  const requests = Object.freeze(offer.requests.map((request) => Object.freeze({ ...request })))
  return Object.freeze({ message: offer.message, requests })
}

function replyDetails(message: ChatMessage): ReplyDetails {
  return {
    toolCalls: Object.freeze((message.toolCalls ?? []).map(hostToolCall)),
    provenance: provenanceOf(message),
    savedError: savedTurnError(message),
    limitReached: message.limitReached?.message || null,
    reasoningChars: message.reasoning?.length ?? 0,
    withdrawOffer: hostWithdrawOffer(message.withdrawOffer),
    linkedDeliverables: Object.freeze(deliverablesFromReceipts(receiptsOf(message))),
  }
}

/** What a message's copy shows that is not on the message itself. */
interface AroundMessage {
  readonly chatId: string
  readonly writing: boolean
  readonly stopped: boolean
  readonly deliverables: readonly DeliverableRef[]
  readonly cards: readonly FiledApproval[]
  readonly answered: ChatApprovals['answered']
  readonly closed: ChatApprovals['closed']
}

function aroundMessage({ id }: ChatMessage, core: ControllerReading, chatId: string, writingId: string | null): AroundMessage {
  const { answered, closed } = core.approvals
  return {
    chatId,
    writing: id === writingId,
    stopped: core.isStopped(id),
    deliverables: core.deliverablesOf(id),
    cards: core.approvals.of(id),
    answered,
    closed,
  }
}

function sameList<T>(one: readonly T[], other: readonly T[], same: (a: T, b: T) => boolean): boolean {
  return one.length === other.length && one.every((item, index) => same(item, other[index]))
}

/** By value: a saved reply's Deliverables are read off its parts again each time. */
function sameDeliverable(one: DeliverableRef, other: DeliverableRef): boolean {
  return one.id === other.id && one.title === other.title && one.kind === other.kind
}

function sameAround(one: AroundMessage, other: AroundMessage): boolean {
  return one.chatId === other.chatId
    && one.writing === other.writing
    && one.stopped === other.stopped
    && one.answered === other.answered
    && one.closed === other.closed
    && sameList(one.cards, other.cards, Object.is)
    && sameList(one.deliverables, other.deliverables, sameDeliverable)
}

function hostMessage(message: ChatMessage, around: AroundMessage, approvals: ChatApprovals): HostChatMessage {
  const { chatId, writing, stopped, deliverables, cards } = around
  const copy: HostChatMessage = Object.freeze({
    ...replyDetails(message),
    id: message.id,
    role: message.role,
    text: messageText(message),
    knownParts: hostParts(message),
    activity: Object.freeze(activityLines(message)),
    error: hostError(message),
    writing,
    stopped,
    receipts: receiptsOf(message) ?? null,
    above: message.receiptsAbove ?? NO_LINES,
    deliverables,
    approvals: Object.freeze(cards.map((card) => hostApproval(card, chatId, approvals))),
    taskCards: Object.freeze(taskCardsOf(message)),
  })
  return keptWithSource(copy, { message, chatId })
}

/** Each message's last copy, with what it was made from besides the message; an entry goes with its message. */
const KEPT_COPIES = new WeakMap<ChatMessage, { readonly around: AroundMessage; readonly copy: HostChatMessage }>()

/** The message's copy: the one made before, while the message and what is around it are the same. */
function keptCopy(message: ChatMessage, around: AroundMessage, approvals: ChatApprovals): HostChatMessage {
  const kept = KEPT_COPIES.get(message)
  if (kept && sameAround(kept.around, around)) return kept.copy
  const copy = hostMessage(message, around, approvals)
  KEPT_COPIES.set(message, { around, copy })
  return copy
}

/** The conversation as shown (a stopped reply kept), each message copied for a theme, and its title. */
export function hostMessages(core: ControllerReading, view: ChatConversationView): HostMessages {
  const reply = core.streaming ? latestReply(core.messages) : undefined
  const writingId = reply?.id ?? null
  const chatId = view.chatId ?? ''
  const { approvals } = core
  return Object.freeze({
    title: chatTitle(core.messages, view.title),
    list: Object.freeze(
      core.messages.map((message) => keptCopy(message, aroundMessage(message, core, chatId, writingId), approvals)),
    ),
  })
}

function hostSummary(chat: Chat): HostChatSummary {
  return Object.freeze({ id: chat.id, title: chat.title, updatedAt: chat.updatedAt, preview: chat.lastMessagePreview ?? null })
}

/** A list of conversations, copied for a theme. */
export function hostSummaries(chats: readonly Chat[]): readonly HostChatSummary[] {
  return Object.freeze(chats.map(hostSummary))
}
