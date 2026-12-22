/**
 * PRD-306 — the interview cards answered on this page. A chat's live message keeps the card as it was asked until the
 * chat is read again, so the locked card is held here and wins over it, also after the list draws the message anew.
 * `unsent` is the follow-up that could not go out (a turn was running), offered again under the card.
 */
import { create } from 'zustand'
import type { TurnGrillMeCard } from '@/types'

export interface AnsweredInterview {
  readonly card: TurnGrillMeCard
  readonly unsent: string | null
  readonly note: string | null
}

interface GrillMeState {
  readonly answered: Readonly<Record<string, AnsweredInterview>>
  readonly hold: (interview: AnsweredInterview) => void
}

export function interviewKey(card: Pick<TurnGrillMeCard, 'messageId' | 'cardId'>): string {
  return `${card.messageId}:${card.cardId}`
}

export const useGrillMeStore = create<GrillMeState>((set) => ({
  answered: {},
  hold: (interview) =>
    set((state) => ({ answered: { ...state.answered, [interviewKey(interview.card)]: interview } })),
}))
