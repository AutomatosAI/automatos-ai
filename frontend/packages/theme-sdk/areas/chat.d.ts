/**
 * PRD-261 A-11b — SDK area `chat` (frontend/lib/theme-sdk/chat.ts): a theme's chat screen on the host's chat
 * controller, the conversation lists, New chat and the receipt lines. Everything returned is a frozen,
 * theme-neutral copy.
 *
 * useChatController is called twice, the way Play's chat is built: without an argument in the chat page (the
 * conversation on screen, or null while it opens), then with that conversation in a child keyed by
 * `conversation.key` (its stream and turn). A component calls it one way for its whole life; only a conversation
 * the first call handed out opens a stream.
 *
 * The approval cards on a message (`approvals`, and `looseApprovals` after the conversation) are drawn by the
 * host: pass one to `cards.ToolApproval` or `cards.MissionApproval` (protected surfaces, A-12c).
 *
 * `liveReceiptsOf(part)` reads the turn's receipts off one of the parts `onData` hands over, exactly as the
 * reply will carry them, so a theme can react the moment they arrive.
 *
 * SDK 1.4.0: each message's `knownParts`, its text, brief@1, suggestion@1 and reply_chips@1 parts, checked and
 * frozen, so a theme that owns /chat finds the day's brief by its part. A part of any other type is left out.
 *
 * SDK 1.5.0: who answers and Plan, on the controller. `agentId` and `chooseAgent(id)` pick an agent of the roster
 * (pages/agents' useAgents) for this conversation, or Auto with null; a session agent (`configuration.runtime` 'cli')
 * is refused, as Studio refuses it, and a theme opens one with `HostLink href="/chat?agent=<id>"`: the host's chat,
 * with that agent's Claude Code session. `planMode` and `setPlanMode(on)` are the host's Plan switch, the one Studio's
 * Plan button and `/chat?mode=plan` set. The next message goes with both.
 *
 * SDK 1.7.0: optional fields for a conversation of several people and agents: a message's `author` (HostChatAuthor),
 * and a conversation's `kind` (HostConversationKind) and `members` (HostChatMember). Each is optional, and a personal
 * chat sets none of them: a message with no author is the person's own, or Auto's reply. Read them only where set.
 */

import type { WithdrawOffer } from './cards'
import type { Brief } from './proactive'

export type HostChatRole = 'system' | 'user' | 'assistant'
export type HostChatStatus = 'idle' | 'streaming' | 'error'

/** What one call of a turn did, written by the platform from the call that ran (PRD-256). */
export interface HostReceipt {
  readonly action: string
  readonly kind: 'read' | 'write'
  /** waiting: an ask for the owner's click, its approval card raised. */
  readonly status: 'done' | 'refused' | 'skipped' | 'waiting'
  readonly subject: string
  readonly effect: string
  readonly link: string | null
  readonly reason: string | null
}

/** The turn's receipts as one stream part carries them (liveReceiptsOf), before the reply shows them. */
export interface HostLiveReceipts {
  readonly receipts: readonly HostReceipt[]
  /** The lines the platform puts above the reply (a refused write, work not done). */
  readonly above: readonly string[]
  /** The model the frame names; null when it names none. */
  readonly model: string | null
}

/** A Deliverable a reply made live this page session. */
export interface HostDeliverable {
  readonly id: string
  readonly title: string
  readonly kind: 'document' | 'image' | 'video'
}

/** A Mission the turn suggests (the core's mission-suggestion part). */
export interface HostMissionSuggestion {
  readonly goal: string
  readonly complexity: string
  readonly agentId?: number | string
}

/** A ticket the reply filed or checked, for cards.TaskCard. */
export interface HostTaskCard {
  readonly id: number
  readonly number?: string | null
  readonly title: string
  readonly status: string
  readonly assigned_agent: string
  readonly runtime?: string | null
  readonly last_tool?: string | null
  readonly files_touched?: number
  readonly exit_reason?: string | null
  readonly denials?: number
  readonly started_at?: string | null
  readonly completed_at?: string | null
}

/** One tool call of a reply, as its tool lines show it (PRD-238 S3). */
export interface HostToolCall {
  readonly toolCallId: string
  readonly toolName: string
  readonly state: 'running' | 'completed' | 'error'
  /** The call's input as the model sent it (a query, a page, a title), unchecked. */
  readonly input?: unknown
  readonly error?: string
  readonly durationMs?: number
  /** The server's one-line result headline, never a raw payload. */
  readonly summary?: string
  /** The loop de-duplicated this call: it never ran. */
  readonly skipped: boolean
  /** An ask for the owner's click: it waits on its card, it did not fail. */
  readonly waiting: boolean
}

/** A reply that failed in words. */
export interface HostChatError {
  readonly message: string
  readonly code: string | null
}

/** A message's words, as one of its parts (SDK 1.4.0, `knownParts`). */
export interface HostTextPart {
  readonly type: 'text'
  readonly text: string
}

/** The day's brief, posted beside its text: find the brief by this part, never by its prose. */
export interface HostBriefPart {
  readonly type: 'brief@1'
  readonly brief: Brief
}

/** A suggestion Auto posted into the thread: its id, the row useSuggestions lists and Start and Hide take. */
export interface HostSuggestionPart {
  readonly type: 'suggestion@1'
  readonly suggestion_id: string
}

/**
 * The short answers Auto offered under its message: the chips the host draws, two or three, each at most 24
 * characters, Auto's words (mark them data-ai-generated). A tap is the person's own message: send the chip's text
 * with the controller's `send`, or place cards.ReplyChips. There is no route of its own.
 */
export interface HostReplyChipsPart {
  readonly type: 'reply_chips@1'
  readonly replies: readonly string[]
}

/** A message part a theme can read; a part of any other type is left out. */
export type HostMessagePart = HostTextPart | HostBriefPart | HostSuggestionPart | HostReplyChipsPart

/**
 * An approval a reply raised: a tool approval (a grant) or a Mission plan. The host draws it
 * (cards.ToolApproval, cards.MissionApproval: protected surfaces); the theme only places it.
 */
export interface HostChatApproval {
  readonly key: string
  readonly kind: 'tool' | 'mission'
  /** The reply that raised it. */
  readonly replyId: string
  /** waiting for the owner; answered (the card shows the outcome); closed (gone). */
  readonly status: 'waiting' | 'answered' | 'closed'
  readonly filedAt: Date
  /** The conversation it belongs to ('' for a new chat the backend has not named yet). */
  readonly chatId: string
  /** The card's own data, checked off the wire; the host's card reads it. */
  readonly data: unknown
  /** The card's decision went through. */
  readonly answered: () => void
  /** The card closed. */
  readonly closed: () => void
}

/** Who wrote a message: a person (`user`, their users.id) or an agent (`agent`, its agents.id) (SDK 1.7.0). */
export interface HostChatAuthor {
  readonly type: 'user' | 'agent'
  readonly id: number
  readonly name: string
}

/** What a conversation is (SDK 1.7.0): a person's own chat, one of Auto's, or a room of people and agents. */
export type HostConversationKind = 'user' | 'auto' | 'room'

/** One member of a room conversation (SDK 1.7.0): a person or an agent, and their role in the room. */
export interface HostChatMember {
  readonly type: 'user' | 'agent'
  readonly id: number
  readonly name: string
  /** The member's role in the room (`owner`, `member`, `viewer`, or a kind a module adds). */
  readonly roomRole: string
}

/** One message as a theme draws it. */
export interface HostChatMessage {
  readonly id: string
  readonly role: HostChatRole
  /** The words: the text parts, or the content when there are none. */
  readonly text: string
  /**
   * The message's parts of the types a theme can read, in its order, each checked and frozen (SDK 1.4.0). A part of
   * another type, or one that isn't what its type says, is left out. brief@1, suggestion@1 and reply_chips@1 count on
   * Auto's messages only.
   */
  readonly knownParts: readonly HostMessagePart[]
  /** The reply's activity lines (narration, a long tool's progress). */
  readonly activity: readonly string[]
  readonly error: HostChatError | null
  /** This reply is the one being written now. */
  readonly writing: boolean
  /** Stop ended this reply; its words so far stay (P260-FX-30). */
  readonly stopped: boolean
  /** The turn's receipts; null for a message from before PRD-256. */
  readonly receipts: readonly HostReceipt[] | null
  /** The lines the platform puts above the reply (a refused write, work not done). */
  readonly above: readonly string[]
  readonly deliverables: readonly HostDeliverable[]
  /** The approval cards this reply raised that the owner has not closed. */
  readonly approvals: readonly HostChatApproval[]
  readonly taskCards: readonly HostTaskCard[]
  /** The reply's tool calls, in the order they started. */
  readonly toolCalls: readonly HostToolCall[]
  /** Who wrote the reply when the turn didn't ("Auto · background"); null for a reply of the turn. */
  readonly provenance: string | null
  /** A failed turn the server saved, in its words: the reply is that failure, never an answer. */
  readonly savedError: string | null
  /** A cap that ended the reply's turn, in words; null when none did. */
  readonly limitReached: string | null
  /** The length of the model's reasoning on this reply: its growth is the model thinking. */
  readonly reasoningChars: number
  /** The owner said no while a request still waits on a yes: place it in cards.WithdrawOfferCard. */
  readonly withdrawOffer: WithdrawOffer | null
  /** The Deliverables the reply's done receipts link to, each id checked by the host. */
  readonly linkedDeliverables: readonly HostDeliverable[]
  /**
   * Who wrote the message, in a conversation of several people and agents (SDK 1.7.0). Not set on a personal chat's
   * messages: a message with no author is the person's own, or Auto's reply, as before 1.7.0.
   */
  readonly author?: HostChatAuthor
}

/** A conversation the chat page shows. Pass it back to useChatController in a child keyed by `key`. */
export interface HostChatConversation {
  /** Changes only when another conversation is shown. */
  readonly key: string
  /** null for a new chat until the backend names it. */
  readonly chatId: string | null
  readonly title: string | null
  /** What the conversation is (SDK 1.7.0). Not set on a personal chat. */
  readonly kind?: HostConversationKind
  /** Who is in it, when it is a room (SDK 1.7.0). Not set on a personal chat. */
  readonly members?: readonly HostChatMember[]
}

/** Words for the message box; a new serial puts them in a fresh box. */
export interface HostChatDraft {
  readonly text: string
  readonly serial: number
}

/** A theme's own link to a new chat with words waiting (`/chat?<param>=<words>`), read once. */
export interface HostChatDraftLink {
  readonly param: string
  /** The words the link asks for, or null (none, or nothing safe). */
  readonly read: (params: Pick<URLSearchParams, 'get'> | null) => string | null
}

export interface HostChatOnScreenOptions {
  /** Pass a module-level constant: a new object every render reads the link again. */
  readonly draftLink?: HostChatDraftLink
}

export interface HostChatOnScreen {
  /** null while the session loads, a link or a cold start settles, or a conversation loads. */
  readonly conversation: HostChatConversation | null
  /** A draft link's words, until the chat screen takes them. */
  readonly draft: HostChatDraft | null
  /** The words are in the box: later new chats start empty. */
  readonly takeDraft: () => void
}

/** What a turn tells the theme beyond its messages (a mascot's cues). */
export type HostChatTurnEvent =
  | { readonly type: 'deliverable-added' }
  | { readonly type: 'approval-waiting' }
  | { readonly type: 'approval-settled' }
  | { readonly type: 'turn-failed'; readonly code: string | null }

export interface HostChatControllerOptions {
  /** Each data part of the stream as it arrives, unchecked, before the turn reads it. */
  readonly onData?: (part: unknown) => void
  readonly onEvent?: (event: HostChatTurnEvent) => void
}

/** One conversation's chat: what the screen draws and what it calls. */
export interface HostChatController {
  readonly conversation: HostChatConversation
  /** The conversation's title, or its first words, or "New chat". */
  readonly title: string
  /** The conversation as shown: a reply you stopped stays. */
  readonly messages: readonly HostChatMessage[]
  readonly status: HostChatStatus
  readonly streaming: boolean
  readonly errorCode: string | null
  /**
   * The workspace's credits are used up: the send was refused with `credits_exhausted`
   * (cards.TrialExhaustedBanner). The name predates billing in credits, when the trial was the only credit.
   */
  readonly trialExhausted: boolean
  readonly suggestion: HostMissionSuggestion | null
  /** The Mission the chat is planning, once one is (cards.MissionCreatedCard). */
  readonly planningMissionId: string | null
  /** Open approval cards whose reply left the conversation (Try again, a failed request): shown after it. */
  readonly looseApprovals: readonly HostChatApproval[]
  /** A card still waits for the owner. */
  readonly approvalWaiting: boolean
  /** Sends the words; false (nothing sent) while a turn runs, or on a page with no host AI label (PRD-264). */
  readonly send: (text: string) => boolean
  /** Asks the owner's last message again; false while a turn runs, or on a page with no host AI label. */
  readonly retry: () => boolean
  /** Keeps the reply being written, then stops the turn (here and on the server). */
  readonly stop: () => void
  /** The agent the next message goes to, an id from pages/agents' useAgents; null for Auto, as each conversation starts (SDK 1.5.0). */
  readonly agentId: number | null
  /**
   * Picks who answers the next message: an agent of the roster, or null for Auto (true). False, and nothing changes,
   * for a session agent (`configuration.runtime` 'cli': it is never a chat partner, as in Studio; link to
   * `/chat?agent=<id>` to open its session), for an id the roster doesn't have, and while the roster loads. Anything
   * but a whole number or null throws (SDK 1.5.0).
   */
  readonly chooseAgent: (id: number | null) => boolean
  /** Plan is on: the next message asks for research and a plan, nothing is run. The host's switch, Studio's own (SDK 1.5.0). */
  readonly planMode: boolean
  /** Turns Plan on or off for this chat and Studio's alike (on turns Mission mode off); anything but true or false throws (SDK 1.5.0). */
  readonly setPlanMode: (on: boolean) => void
}

/** A conversation in a list. */
export interface HostChatSummary {
  readonly id: string
  readonly title: string
  readonly updatedAt: string
  /** The latest message's words, cut by the server; null when none. */
  readonly preview: string | null
}

export type HostConversationListState =
  | { readonly status: 'loading' }
  | { readonly status: 'failed'; readonly retry: () => void }
  | { readonly status: 'loaded'; readonly chats: readonly HostChatSummary[] }

export interface HostRecentChats {
  readonly chats: readonly HostChatSummary[]
  /** The conversation the chat shows now; null for a new chat. */
  readonly activeChatId: string | null
}

export interface HostStartChat {
  /** A fresh new chat, then the chat page; nothing until `ready`. */
  readonly startChat: () => void
  readonly ready: boolean
}

/** The conversation on screen, then one conversation's chat (the conversation it handed out, in a keyed child). */
export declare function useChatController(conversation: HostChatConversation, options?: HostChatControllerOptions): HostChatController
export declare function useChatController(options?: HostChatOnScreenOptions): HostChatOnScreen

/** The caller's conversations, newest first (at most `limit`, the host's default when omitted). */
export declare function useConversationList(limit?: number): HostConversationListState

/** The latest conversations for a sidebar, and the one on screen. */
export declare function useRecentChats(limit?: number): HostRecentChats

/** New chat: a fresh draft in the host's chat session, then the chat page. */
export declare function useStartChat(): HostStartChat

/** One receipt in the host's plain words ("#0422: moved to Done"), the same in every theme. */
export declare function receiptLine(receipt: HostReceipt): string

/** A done receipt's page, only when it is a path in this app that HostLink takes; else null. */
export declare function receiptLink(receipt: HostReceipt): string | null

/** Whether a done write touched a card on the board (named by its number). */
export declare function movedSomethingOnTheBoard(receipts: readonly HostReceipt[]): boolean

/**
 * The turn's receipts on one of onData's parts: the receipts frame on a `tool-data` part, read as the host reads
 * it for the reply (only real receipts; the lines above the reply; the model it names). null for any other part,
 * and for a frame without a list.
 */
export declare function liveReceiptsOf(part: unknown): HostLiveReceipts | null
