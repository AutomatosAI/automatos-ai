/**
 * PRD-306 — the `grill_me_card@1` part: the interview Auto asked under a reply (`platform_ask_interview`), read off the
 * wire with checks, as ./dashboard-card-part.ts reads its part.
 *
 * The backend writes it (modules/tools/execution/grill_me_card.py) and one submit locks it; the bounds here are its
 * bounds. A part that is not all of that is left out, never thrown on, and a locked card must hold one answer that fits
 * each question. Every label, prompt and rationale, and what a person typed, is model- or person-written: it stays
 * text, and the card draws it as text. Nothing here mutates what it reads.
 */
import { recordOf } from '@/lib/proactive/wire'
import type { GrillMeAnswer, GrillMeOption, GrillMeQuestion, TurnGrillMeCard } from '@/types'

export const GRILL_ME_CARD_PART = 'grill_me_card@1'
/** The longest answer in a person's own words: the server's bound (`grill_me_card.OTHER_TEXT_MAX`). */
export const OTHER_TEXT_MAX = 1000
const TITLE_MAX = 160
const CONTEXT_MAX = 500
const PROMPT_MAX = 400
const LABEL_MAX = 120
const RATIONALE_MAX = 240
const TARGET_LABEL_MAX = 160
const QUESTIONS_MAX = 10
const OPTIONS_MIN = 2
const OPTIONS_MAX = 6
const ID = /^[a-z0-9_-]{1,32}$/
const CARD_ID = /^gm_[0-9a-f]{8}$/
/** A saved message's id: it goes into the submit's path. */
const MESSAGE_ID = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i

/** Some trimmed text of 1 to `max` characters; undefined otherwise. */
function textOf(value: unknown, max: number): string | undefined {
  const text = typeof value === 'string' ? value.trim() : ''
  return text !== '' && [...text].length <= max ? text : undefined
}

/** The text, or null for none; undefined for a value that is neither. */
function textOrNull(value: unknown, max: number): string | null | undefined {
  return value === null || value === undefined ? null : textOf(value, max)
}

/** A linked thing's name, or what it is when the card doesn't say. */
function nameOf(value: unknown, otherwise: string): string {
  return textOf(value, TARGET_LABEL_MAX) ?? otherwise
}

/** Every item read, or undefined when one is not what it says, two share an id, or there are too few or too many. */
function allOf<T extends { readonly id: string }>(
  value: unknown, read: (item: unknown) => T | undefined, min: number, max: number,
): readonly T[] | undefined {
  if (!Array.isArray(value) || value.length < min || value.length > max) return undefined
  const items = value.map(read).filter((item): item is T => item !== undefined)
  return items.length === value.length && new Set(items.map((item) => item.id)).size === items.length ? items : undefined
}

function optionOf(value: unknown): GrillMeOption | undefined {
  const option = recordOf(value)
  const label = textOf(option?.label, LABEL_MAX)
  const rationale = textOrNull(option?.rationale, RATIONALE_MAX)
  if (typeof option?.id !== 'string' || !ID.test(option.id) || label === undefined || rationale === undefined) return undefined
  return { id: option.id, label, rationale, recommended: option.recommended === true }
}

function questionOf(value: unknown): GrillMeQuestion | undefined {
  const question = recordOf(value)
  const prompt = textOf(question?.prompt, PROMPT_MAX)
  const options = allOf(question?.options, optionOf, OPTIONS_MIN, OPTIONS_MAX)
  if (typeof question?.id !== 'string' || !ID.test(question.id) || prompt === undefined || options === undefined) return undefined
  return { id: question.id, prompt, multiSelect: question.multi_select === true, allowOther: question.allow_other === true, options }
}

/** The saved answer to `question` in `answers`; undefined when there is none that fits it. */
function answerTo(question: GrillMeQuestion, answers: readonly unknown[]): GrillMeAnswer | undefined {
  const answer = answers.map(recordOf).find((given) => given?.question_id === question.id)
  const selected: unknown = answer?.selected_option_ids
  if (!answer || !Array.isArray(selected)) return undefined
  const declared = new Set(question.options.map((option) => option.id))
  if (!selected.every((id): id is string => typeof id === 'string' && declared.has(id))) return undefined
  const otherText = typeof answer.other_text === 'string' && answer.other_text !== '' ? answer.other_text : null
  return { questionId: question.id, selectedOptionIds: selected, otherText, skipped: answer.skipped === true }
}

/** The interview a `grill_me_card@1` part holds, on the message `messageId`; undefined for anything else. */
export function grillMeCardOfPart(value: unknown, messageId: unknown): TurnGrillMeCard | undefined {
  const part = recordOf(value)
  if (part?.type !== GRILL_ME_CARD_PART || typeof messageId !== 'string' || !MESSAGE_ID.test(messageId)) return undefined
  const title = textOf(part.title, TITLE_MAX)
  const context = textOrNull(part.context, CONTEXT_MAX)
  const questions = allOf(part.questions, questionOf, 1, QUESTIONS_MAX)
  if (typeof part.card_id !== 'string' || !CARD_ID.test(part.card_id)) return undefined
  if (title === undefined || context === undefined || questions === undefined) return undefined
  const locked = part.locked === true
  const given: readonly unknown[] = locked && Array.isArray(part.answers) ? part.answers : []
  const answers = locked ? questions.map((question) => answerTo(question, given)) : []
  if (!answers.every((answer): answer is GrillMeAnswer => answer !== undefined)) return undefined
  return Object.freeze({
    cardId: part.card_id, messageId, title, context, questions, locked, answers,
    linkedTicket: typeof part.target_task_id === 'number' ? nameOf(part.target_task_label, 'a ticket') : null,
    linkedDeliverable: typeof part.target_deliverable_id === 'string' ? nameOf(part.target_deliverable_label, 'a Deliverable') : null,
    answeredBy: locked && typeof part.answered_by === 'string' ? part.answered_by : null,
    answeredAt: locked && typeof part.answered_at === 'string' ? part.answered_at : null,
  })
}

/** The last good interview in a list of parts, live or saved; a message carries one at most. */
export function grillMeCardOfParts(parts: unknown, messageId: unknown): TurnGrillMeCard | undefined {
  const list: readonly unknown[] = Array.isArray(parts) ? parts : []
  return list
    .map((part) => grillMeCardOfPart(part, messageId))
    .filter((card): card is TurnGrillMeCard => card !== undefined)
    .at(-1)
}
