/**
 * PRD-306 — what a person has filled in on an interview card before it is submitted. Pure: each change is a new draft.
 *
 * A question that takes one answer holds one option or the person's own words, never both; one that takes several may
 * hold both. Skipping clears what was chosen, and choosing clears the skip. Nothing is chosen at first: the option Auto
 * recommends carries a badge, and is the person's to pick.
 */
import type { GrillMeQuestion } from '@/types'
import { OTHER_TEXT_MAX } from './grill-me-card-part'

export interface QuestionDraft {
  readonly selected: readonly string[]
  /** The person's own words are part of the answer. */
  readonly other: boolean
  /** Kept while another option is chosen, so changing back loses nothing. */
  readonly otherText: string
  readonly skipped: boolean
}

export type InterviewDraft = Readonly<Record<string, QuestionDraft>>

/** One answer as the submit route takes it. */
export interface SubmittedAnswer {
  readonly question_id: string
  readonly selected_option_ids: readonly string[]
  readonly other_text: string | null
  readonly skipped: boolean
}

export const UNANSWERED: QuestionDraft = Object.freeze({ selected: [], other: false, otherText: '', skipped: false })

export function draftOf(draft: InterviewDraft, questionId: string): QuestionDraft {
  // An own entry only: an id such as `constructor` is allowed, and every object inherits one.
  return Object.prototype.hasOwnProperty.call(draft, questionId) ? draft[questionId] : UNANSWERED
}

export function withOption(held: QuestionDraft, question: GrillMeQuestion, optionId: string): QuestionDraft {
  if (!question.multiSelect) return { ...held, selected: [optionId], other: false, skipped: false }
  const chosen = held.selected.includes(optionId)
  const selected = chosen ? held.selected.filter((id) => id !== optionId) : [...held.selected, optionId]
  return { ...held, selected, skipped: false }
}

export function withOther(held: QuestionDraft, question: GrillMeQuestion): QuestionDraft {
  if (!question.multiSelect) return { ...held, selected: [], other: true, skipped: false }
  return { ...held, other: !held.other, skipped: false }
}

export function withOtherText(held: QuestionDraft, text: string): QuestionDraft {
  return { ...held, otherText: text.slice(0, OTHER_TEXT_MAX) }
}

export function asSkipped(held: QuestionDraft): QuestionDraft {
  return { ...held, selected: [], other: false, skipped: true }
}

/** Skipped, or answered with something: an open box for the person's own words must hold some. */
export function isAnswered(held: QuestionDraft): boolean {
  if (held.skipped) return true
  return held.other ? held.otherText.trim() !== '' : held.selected.length > 0
}

export function answersOf(questions: readonly GrillMeQuestion[], draft: InterviewDraft): readonly SubmittedAnswer[] {
  return questions.map((question) => {
    const held = draftOf(draft, question.id)
    return {
      question_id: question.id,
      selected_option_ids: held.selected,
      other_text: held.other ? held.otherText.trim() : null,
      skipped: held.skipped,
    }
  })
}
