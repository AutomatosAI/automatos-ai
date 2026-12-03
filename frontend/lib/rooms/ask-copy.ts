/**
 * PRD-289 Wave 2 (D14, US-205) — the words an ask's line in a room reads: "Scout asked Ada · waiting", "Ada answered
 * Scout". The four states have a label each. A refused or timed-out ask may carry a reason code from the backend; a
 * code listed here reads as a plain sentence, and any other code shows no reason at all (never the raw code).
 */
import type { AskState } from './types'

export const ASKED = 'asked'
export const ANSWERED = 'answered'
/** A note on a refused or timed-out ask is a reply, not an answer. */
export const REPLIED_TO = 'replied to'

export const ASK_STATE_LABELS: Readonly<Record<AskState, string>> = Object.freeze({
  waiting: 'waiting',
  answered: 'answered',
  refused: 'refused',
  timed_out: 'timed out',
})

/** The states an ask has ended without an answer in; only these show a reason. */
export const UNANSWERED_STATES: ReadonlySet<string> = new Set<string>(['refused', 'timed_out'] satisfies AskState[])

/**
 * The reason codes the room knows (PRD-289 §5.5's limits), each as the sentence it shows. The backend sets them on a
 * refused or timed-out ask: past the hop limit (`AGENT_ASK_MAX_HOPS`), past the chain limit (`AGENT_ASK_MAX_TURNS`),
 * an agent asked that is not in the room, an agent asked that cannot answer now, no reply in the time waited, the
 * person the ask was for no longer able to post in the room, and an agent asked that could not answer.
 */
export const ASK_REASONS: ReadonlyMap<string, string> = new Map([
  ['hop_limit', 'It had been passed on too many times.'],
  ['chain_limit', 'Agents had already answered too many times for this message.'],
  ['not_in_room', 'The agent asked is not in this room.'],
  ['agent_unavailable', 'The agent asked cannot answer now.'],
  ['no_reply', 'No answer came in time.'],
  ['person_left', 'The person this was for can no longer post in this room.'],
  ['could_not_answer', 'The agent asked could not answer.'],
])

/** The state's label, or null for a state this page does not know. */
export function askStateLabel(state: string): string | null {
  return Object.prototype.hasOwnProperty.call(ASK_STATE_LABELS, state) ? ASK_STATE_LABELS[state as AskState] : null
}

/** The reason's sentence: only for a refused or timed-out ask, and only for a known code. */
export function askReason(state: string, code: string | null | undefined): string | null {
  if (!code || !UNANSWERED_STATES.has(state)) return null
  return ASK_REASONS.get(code) ?? null
}
