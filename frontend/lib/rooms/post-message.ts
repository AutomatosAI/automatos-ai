/**
 * PRD-289 Wave 1 (US-108, §5.3, §5.7, D11) — posting in a room. `POST /api/rooms/{id}/messages` answers one of two ways,
 * and the page knows which to expect because it sent the mentions:
 *
 * - no agent mentioned: 201 JSON, the saved message;
 * - an agent mentioned: 200 `text/plain`, the chat's AI SDK data stream (the frames `POST /api/chat` sends), with the
 *   person's saved message's id in the `X-Room-Message-Id` header. Before each agent's frames comes one data frame,
 *   `d:{"type":"room-turn","data":{"agentId","agentName","replyTo"}}` (the backend's `format_aisdk_data`); up to three
 *   agents answer one after another in one response.
 *
 * The stream's lines are read by the chat's own line reader (lib/chat/turn-frames.ts parseChatLine), which knows the
 * room-turn frame; this folds them into one pending reply per agent. A refusal answers the backend's own sentence.
 *
 * The request goes to the backend itself, with apiClient's base URL and headers (the board stream's way,
 * hooks/use-board-event-stream.ts): apiClient.request parses JSON and cannot hand over a stream, and the app's /api/chat
 * proxy adds a server key, which a room refuses.
 */
import { apiClient } from '@/lib/api-client'
import { approvalsInPart, type ApprovalCard } from '@/lib/chat/approvals'
import { withoutNarration } from '@/lib/chat/narration'
import { liveReceipts, liveReceiptsFromToolData } from '@/lib/chat/receipts'
import { parseChatLine, type ChatFrame } from '@/lib/chat/turn-frames'
import { withSession } from '@/lib/enterprise/session-transport'
import type { Receipt } from '@/types'
import { roomMessagesPath } from './api'
import { detailSentence } from './errors'
import type { PostRoomMessageInput, RoomMessage } from './types'

const MAX_PROGRESS_LINES = 12

/** One mentioned agent's reply as it is written. */
export interface RoomTurn {
  readonly agentId: number
  readonly agentName: string
  /** The message it answers (the person's), as the frame names it. */
  readonly replyTo: string | null
  readonly text: string
  readonly reasoning?: string
  readonly progress?: readonly string[]
  readonly receipts?: readonly Receipt[]
  readonly receiptsAbove?: readonly string[]
  readonly approvals?: readonly ApprovalCard[]
}

export interface RoomPostHandlers {
  /**
   * The person's message is saved, with this id: the `X-Room-Message-Id` header when the browser shows it (across
   * origins only if the server's CORS list exposes it), else the `replyTo` of the first room-turn frame. A stream with
   * neither never calls it; the refetch at its end still puts the saved rows in place.
   */
  readonly onPosted: (messageId: string) => void
  /** The replies so far, every time one changes. */
  readonly onTurns: (turns: readonly RoomTurn[]) => void
}

export type RoomPostOutcome =
  | { readonly kind: 'saved'; readonly message: RoomMessage }
  | { readonly kind: 'streamed'; readonly messageId: string | null; readonly error: string | null }
  | { readonly kind: 'refused'; readonly status: number; readonly message: string }
  | { readonly kind: 'failed'; readonly message: string }
  | { readonly kind: 'aborted' }

export const MESSAGE_ID_HEADER = 'X-Room-Message-Id'
export const SEND_FAILED = 'The message was not sent. Check your connection and try again.'
/** The message was saved but the reply's stream broke off; the room shows whatever was saved. */
export const REPLY_INTERRUPTED = 'Your message was sent, but the reply stopped arriving. The room shows what was saved.'
const REFUSED_FALLBACK = 'The message was not sent.'
const JSON_TYPE = 'application/json'
const LOG_PREFIX = '[room-post]'

interface StreamState {
  readonly turns: readonly RoomTurn[]
  readonly error: string | null
}

const START: StreamState = Object.freeze({ turns: Object.freeze([]) as readonly RoomTurn[], error: null })

/** The body the backend takes: one text part, the mentions as data, and the message answered when there is one. */
export function postBody(input: PostRoomMessageInput): Record<string, unknown> {
  return {
    parts: [{ type: 'text', text: input.text }],
    mentions: input.mentions.map((mention) => ({ type: mention.type, id: mention.id })),
    ...(input.replyTo ? { replyTo: input.replyTo } : {}),
  }
}

function withLastTurn(state: StreamState, next: (last: RoomTurn) => RoomTurn): StreamState {
  const last = state.turns[state.turns.length - 1]
  if (!last) return state // frames before any room-turn name no agent: nothing to attribute them to
  return { ...state, turns: [...state.turns.slice(0, -1), next(last)] }
}

function appendProgress(existing: readonly string[] | undefined, line: string): readonly string[] {
  const trimmed = line.trim()
  if (!trimmed) return existing ?? []
  return [...(existing ?? []).slice(-(MAX_PROGRESS_LINES - 1)), trimmed]
}

function mergeApprovals(
  existing: readonly ApprovalCard[] | undefined,
  raised: readonly ApprovalCard[],
): readonly ApprovalCard[] | undefined {
  if (raised.length === 0) return existing
  const seen = new Set((existing ?? []).map((card) => card.key))
  const fresh = raised.filter((card) => !seen.has(card.key))
  return fresh.length > 0 ? [...(existing ?? []), ...fresh] : existing
}

function foldToolData(last: RoomTurn, data: Readonly<Record<string, unknown>>): RoomTurn {
  const forwarded = { type: 'tool-data', data }
  const liveRec = liveReceiptsFromToolData(forwarded)
  const raised = approvalsInPart(forwarded)
  const approvals = mergeApprovals(last.approvals, raised)
  if (!liveRec && approvals === last.approvals) return last
  return {
    ...last,
    ...(liveRec?.receipts !== undefined ? { receipts: liveRec.receipts } : {}),
    ...(liveRec?.receiptsAbove !== undefined ? { receiptsAbove: liveRec.receiptsAbove } : {}),
    ...(approvals !== undefined ? { approvals } : {}),
  }
}

/** One frame folded into the replies: a room-turn opens one, text/thinking/receipts/approvals fill the latest. */
export function foldRoomFrame(state: StreamState, frame: ChatFrame): StreamState {
  switch (frame.kind) {
    case 'room-turn':
      return { ...state, turns: [...state.turns, { agentId: frame.agentId, agentName: frame.agentName, replyTo: frame.replyTo, text: '' }] }
    case 'text':
      return withLastTurn(state, (last) => ({ ...last, text: last.text + frame.text }))
    case 'narration':
      return withLastTurn(state, (last) => {
        const cleaned = withoutNarration(last.text, frame.text)
        if (frame.retracted === true || !frame.text.trim()) return { ...last, text: cleaned }
        return { ...last, text: cleaned, progress: appendProgress(last.progress, frame.text) }
      })
    case 'reasoning':
      return withLastTurn(state, (last) => ({ ...last, reasoning: (last.reasoning ?? '') + frame.delta }))
    case 'progress':
      return withLastTurn(state, (last) => ({ ...last, progress: appendProgress(last.progress, frame.text) }))
    case 'tool-data':
      return withLastTurn(state, (last) => foldToolData(last, frame.data))
    case 'receipts':
      return withLastTurn(state, (last) => {
        const liveRec = liveReceipts(frame.data)
        if (!liveRec.receipts && !liveRec.receiptsAbove) return last
        return {
          ...last,
          ...(liveRec.receipts !== undefined ? { receipts: liveRec.receipts } : {}),
          ...(liveRec.receiptsAbove !== undefined ? { receiptsAbove: liveRec.receiptsAbove } : {}),
        }
      })
    case 'error':
      return { ...state, error: frame.message }
    default:
      return state
  }
}

function foldLines(state: StreamState, lines: readonly string[], onTurns: RoomPostHandlers['onTurns']): StreamState {
  return lines.reduce((current, line) => {
    const frame = parseChatLine(line)
    if (frame === null) return current
    const next = foldRoomFrame(current, frame)
    if (next.turns !== current.turns) onTurns(next.turns)
    return next
  }, state)
}

/** Read the whole stream, telling `onTurns` as replies open and fill; the turn's error, if it ended in one. */
export async function readRoomStream(
  body: ReadableStream<Uint8Array>,
  onTurns: RoomPostHandlers['onTurns'],
): Promise<string | null> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let state = START
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      const lines = (buffer + decoder.decode(value, { stream: true })).split('\n')
      buffer = lines.pop() ?? ''
      state = foldLines(state, lines, onTurns)
    }
    state = foldLines(state, [buffer + decoder.decode()], onTurns)
    return state.error
  } finally {
    reader.releaseLock()
  }
}

async function refusalOf(response: Response): Promise<RoomPostOutcome> {
  let sentence: string | null = null
  try {
    const body: unknown = await response.json()
    sentence = body !== null && typeof body === 'object' ? detailSentence((body as { detail?: unknown }).detail) : null
  } catch {
    // Not JSON: the fallback sentence below says it was not sent.
  }
  return { kind: 'refused', status: response.status, message: sentence ?? REFUSED_FALLBACK }
}

interface MessageIdTracker {
  readonly onTurns: RoomPostHandlers['onTurns']
  readonly messageId: () => string | null
}

/** The saved message's id: the header's, or else the first room-turn's `replyTo`, told to `onPosted` once. */
function trackMessageId(fromHeader: string | null, handlers: RoomPostHandlers): MessageIdTracker {
  let known = fromHeader
  if (known) handlers.onPosted(known)
  const onTurns = (turns: readonly RoomTurn[]) => {
    const named = known === null ? turns.find((turn) => turn.replyTo)?.replyTo ?? null : null
    if (named) {
      known = named
      handlers.onPosted(named)
    }
    handlers.onTurns(turns)
  }
  return { onTurns, messageId: () => known }
}

/** Read the replies of a message that is already saved: a broken stream is the reply's error, never a failed send. */
async function streamedOutcome(
  body: ReadableStream<Uint8Array>,
  tracker: MessageIdTracker,
  signal: AbortSignal,
): Promise<RoomPostOutcome> {
  try {
    const error = await readRoomStream(body, tracker.onTurns)
    return { kind: 'streamed', messageId: tracker.messageId(), error }
  } catch (error) {
    if (signal.aborted) throw error
    console.warn(LOG_PREFIX, 'the reply stream broke off after the message was saved', error)
    return { kind: 'streamed', messageId: tracker.messageId(), error: REPLY_INTERRUPTED }
  }
}

async function outcomeOf(response: Response, handlers: RoomPostHandlers, signal: AbortSignal): Promise<RoomPostOutcome> {
  if (!response.ok) return refusalOf(response)
  if ((response.headers.get('content-type') ?? '').includes(JSON_TYPE)) {
    return { kind: 'saved', message: (await response.json()) as RoomMessage }
  }
  const tracker = trackMessageId(response.headers.get(MESSAGE_ID_HEADER) || null, handlers)
  if (!response.body) return { kind: 'streamed', messageId: tracker.messageId(), error: null }
  return streamedOutcome(response.body, tracker, signal)
}

/** Post one message, and read the agents' replies when it mentioned any. Never throws. */
export async function postRoomMessage(
  roomId: string,
  input: PostRoomMessageInput,
  handlers: RoomPostHandlers,
  signal: AbortSignal,
): Promise<RoomPostOutcome> {
  try {
    const headers = await apiClient.getAuthHeaders()
    const response = await fetch(`${apiClient.getBaseUrl()}${roomMessagesPath(roomId)}`, withSession({
      method: 'POST',
      headers: { ...headers, 'Content-Type': JSON_TYPE },
      body: JSON.stringify(postBody(input)),
      signal,
    }))
    return await outcomeOf(response, handlers, signal)
  } catch (error) {
    if (signal.aborted) return { kind: 'aborted' }
    console.warn(LOG_PREFIX, 'the message did not reach the room', error)
    return { kind: 'failed', message: SEND_FAILED }
  }
}
