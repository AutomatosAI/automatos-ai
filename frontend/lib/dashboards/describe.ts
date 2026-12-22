/**
 * PRD-300 §5.13 (US-209, US-213, US-214) — describing a dashboard: one chat turn with Auto, sent from the Dashboards
 * page through lib/chat/turn-stream.ts, so it is a normal turn in the person's chat (saved, titled, answered as any
 * other). The page tells Auto where the person is as useChat does (`context`, page key `dashboards`), and a change
 * names the open dashboard, by its title and id, and the tiles attached to the "Tell Auto" bar by their labels, in the
 * words of the turn itself.
 *
 * When a change is waiting unsaved for the open dashboard (Auto's draft or a change made by hand), the turn carries it
 * beside the sentence (`heldDashboard: {id, document}`, the document as it waited before the sentence), so Auto's read
 * of that dashboard during the turn starts from what is on the screen and not from the saved version. It is never in
 * the turn's words or its page context; a new dashboard and the saved version alone send none.
 *
 * As the turn streams, the handlers hear what Auto is doing (its progress and narration lines), its words, the chat's
 * id, and the draft when a `tool-data` frame carries `dashboard_draft` (read by ./parse.ts). The outcome says how the
 * turn ended: a draft, an answer with none, a draft that could not be read, a failure, or Stop. A failure says why, for
 * the screen's own words: Auto was never reached, the AI provider refused the request (the turn's error code
 * `provider_failed`, orchestrator/consumers/chatbot/turn_errors.py), or the turn's own sentence. Never throws.
 */
import { streamChatTurn, type ChatTurnOutcome, type ChatTurnSender, type HeldDashboard } from '@/lib/chat/turn-stream'
import type { PageContext } from '@/lib/page-context'
import {
  DESCRIBE_FAILED,
  DESCRIBE_STOPPED,
  DRAFT_UNREADABLE,
  NO_DRAFT,
  askForDashboard,
  askToChangeDashboard,
  askToChangeTile,
} from './labels'
import { askToChangeTiles } from './labels-tell-auto'
import { parseDashboardDraft } from './parse'
import type { DashboardDraft, PageMessage } from './types'

const DASHBOARDS_ROUTE = '/dashboards'
const DRAFT_KEY = 'dashboard_draft'
const SELECTED_TYPE = 'dashboard'
/** The code of a turn the AI provider refused (turn_errors.py CODE_PROVIDER_FAILED). */
const PROVIDER_REFUSED = 'provider_failed'

/** The open dashboard a change is about, and the labels of the tiles attached to the sentence. */
export interface DescribedDashboard {
  readonly id: string
  readonly title: string
  readonly tileLabels?: readonly string[]
}

export interface DescribeRequest {
  /** The person's own sentence. */
  readonly sentence: string
  /** The chat to continue; null starts a new one, whose id arrives through onChatId. */
  readonly chatId: string | null
  readonly locale?: string | null
  /** For a change: the open dashboard. */
  readonly dashboard?: DescribedDashboard
  /** For a change: the document waiting unsaved for the open dashboard before the sentence; left out when none is. */
  readonly heldDocument?: PageMessage
}

export interface DescribeHandlers {
  readonly onChatId: (chatId: string) => void
  /** What Auto is doing: one progress or narration line, as it arrives. */
  readonly onDoing: (line: string) => void
  /** Auto's words so far, the whole text each time, narration taken out. */
  readonly onWords: (text: string) => void
  /** A draft, as it arrives (a later one replaces an earlier one). */
  readonly onDraft: (draft: DashboardDraft) => void
}

/** Why a turn failed: Auto was never reached, the AI provider refused it, or the turn said why in its own sentence. */
export type TurnFailure = 'unreachable' | 'refused' | 'turn'

export type DescribeOutcome =
  | { readonly kind: 'drafted'; readonly draft: DashboardDraft }
  /** The turn ended with no draft, or with one that could not be read, or was stopped: say `sentence`. */
  | { readonly kind: 'no_draft' | 'unreadable' | 'stopped'; readonly sentence: string }
  /** The turn failed: `sentence` is its own sentence (or the page's), `failure` why. */
  | { readonly kind: 'failed'; readonly sentence: string; readonly failure: TurnFailure }

/** The turn's text: the person's sentence, naming the dashboard and the tiles a change is about. */
export function describeText(request: DescribeRequest): string {
  const dashboard = request.dashboard
  if (dashboard === undefined) return askForDashboard(request.sentence)
  const labels = (dashboard.tileLabels ?? []).filter((label) => label !== '')
  if (labels.length === 0) return askToChangeDashboard(dashboard.title, dashboard.id, request.sentence)
  return labels.length === 1
    ? askToChangeTile(dashboard.title, dashboard.id, labels[0], request.sentence)
    : askToChangeTiles(dashboard.title, dashboard.id, labels, request.sentence)
}

/** The change waiting for the open dashboard, as the turn carries it: only for a change, and only when one waits. */
export function describeHeld(request: DescribeRequest): HeldDashboard | undefined {
  const { dashboard, heldDocument } = request
  if (dashboard === undefined || heldDocument === undefined) return undefined
  return { id: dashboard.id, document: heldDocument }
}

/** Where the person is: the Dashboards page, and the open dashboard for a change. */
export function describeContext(request: DescribeRequest): PageContext {
  const dashboard = request.dashboard
  return dashboard === undefined
    ? { page: 'dashboards', route: DASHBOARDS_ROUTE }
    : {
        page: 'dashboards',
        route: `${DASHBOARDS_ROUTE}/${dashboard.id}`,
        selected: { type: SELECTED_TYPE, id: dashboard.id },
      }
}

interface Seen {
  readonly draft: DashboardDraft | null
  readonly unreadable: boolean
}

/** Why a turn failed: never reached (no answer, or a refusal with no sentence), refused by the provider, or its own. */
export function failureOf(turn: Extract<ChatTurnOutcome, { kind: 'failed' }>): TurnFailure {
  if (turn.reason === 'network' || turn.message === null) return 'unreachable'
  return turn.code === PROVIDER_REFUSED ? 'refused' : 'turn'
}

function outcomeOf(turn: ChatTurnOutcome, seen: Seen): DescribeOutcome {
  if (turn.kind === 'aborted') return { kind: 'stopped', sentence: DESCRIBE_STOPPED }
  if (turn.kind === 'failed') return { kind: 'failed', sentence: turn.message ?? DESCRIBE_FAILED, failure: failureOf(turn) }
  if (seen.draft !== null) return { kind: 'drafted', draft: seen.draft }
  return seen.unreadable ? { kind: 'unreadable', sentence: DRAFT_UNREADABLE } : { kind: 'no_draft', sentence: NO_DRAFT }
}

/** Sends the sentence to Auto as one chat turn and reads it to the end. `send` is the turn's transport. */
export async function describeDashboard(
  request: DescribeRequest,
  handlers: DescribeHandlers,
  signal: AbortSignal,
  send: ChatTurnSender = streamChatTurn,
): Promise<DescribeOutcome> {
  let seen: Seen = { draft: null, unreadable: false }
  const onToolData = (data: Readonly<Record<string, unknown>>) => {
    if (!(DRAFT_KEY in data)) return
    const draft = parseDashboardDraft(data)
    seen = draft === null ? { ...seen, unreadable: true } : { draft, unreadable: false }
    if (draft !== null) handlers.onDraft(draft)
  }
  const held = describeHeld(request)
  const turn = await send(
    {
      chatId: request.chatId,
      text: describeText(request),
      spokenMode: false,
      locale: request.locale,
      context: describeContext(request),
      ...(held === undefined ? {} : { heldDashboard: held }),
    },
    {
      onChatId: handlers.onChatId,
      onText: handlers.onWords,
      onAgent: () => undefined,
      onProgress: handlers.onDoing,
      onNarration: handlers.onDoing,
      onToolData,
    },
    signal,
  )
  return outcomeOf(turn, seen)
}
