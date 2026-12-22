/**
 * PRD-306 — the interview cards answered on this page. A chat's live message keeps the card as it was asked until the
 * chat is read again, so the locked card is held here and wins over it, also after the list draws the message anew.
 * What is filled in but not submitted is held here too: the chat draws its messages anew when an artifact opens.
 * `unsent` is the follow-up that could not go out (a turn was running), offered again under the card.
 */
import { create } from 'zustand'
import type { TurnGrillMeCard } from '@/types'
import type { InterviewDraft } from './grill-me-draft'

export interface AnsweredInterview {
  readonly card: TurnGrillMeCard
  readonly unsent: string | null
  readonly note: string | null
}

/** An open interview as the person left it: what is filled in, and the question they are on. */
export interface OpenedInterview {
  readonly draft: InterviewDraft
  readonly step: number
}

export const NOT_STARTED: OpenedInterview = Object.freeze({ draft: Object.freeze({}), step: 0 })

interface GrillMeState {
  readonly opened: Readonly<Record<string, OpenedInterview>>
  readonly fill: (key: string, next: (held: OpenedInterview) => OpenedInterview) => void
  readonly answered: Readonly<Record<string, AnsweredInterview>>
  readonly hold: (interview: AnsweredInterview) => void
}

export function interviewKey(card: Pick<TurnGrillMeCard, 'messageId' | 'cardId'>): string {
  return `${card.messageId}:${card.cardId}`
}

export const useGrillMeStore = create<GrillMeState>((set) => ({
  answered: {},
  opened: {},
  fill: (key, next) => set((state) => ({ opened: { ...state.opened, [key]: next(state.opened[key] ?? NOT_STARTED) } })),
  // Answered: what was being filled in is spent.
  hold: (interview) =>
    set((state) => {
      const key = interviewKey(interview.card)
      const { [key]: _spent, ...opened } = state.opened
      return { answered: { ...state.answered, [key]: interview }, opened }
    }),
}))
