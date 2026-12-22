/**
 * PRD-306 — submitting an interview card: `PATCH /api/chat/messages/{message_id}/interviews/{card_id}`. The first submit
 * locks it (200) and answers the words the person sends next; a later one is 409 with the card as it was answered.
 */
import { apiClient } from '@/lib/api-client'
import { recordOf } from '@/lib/proactive/wire'
import { roomErrorMessage } from '@/lib/rooms/errors'
import type { TurnGrillMeCard } from '@/types'
import { grillMeCardOfPart } from './grill-me-card-part'
import type { SubmittedAnswer } from './grill-me-draft'

export const SUBMIT_FAILED = 'Your answers could not be saved. Try again.'
export const LINKED_WRITE_SKIPPED = 'The linked ticket or Deliverable was not updated.'
const CONFLICT = 409

export type SubmitOutcome =
  | { readonly kind: 'locked'; readonly card: TurnGrillMeCard; readonly followUp: string; readonly note: string | null }
  | { readonly kind: 'taken'; readonly card: TurnGrillMeCard }
  | { readonly kind: 'failed'; readonly message: string }

function refusalOf(error: unknown, messageId: string): SubmitOutcome {
  const failure = recordOf(error)
  const body = recordOf(failure?.body)
  const card = failure?.status === CONFLICT ? grillMeCardOfPart(body?.card, messageId) : undefined
  return card?.locked ? { kind: 'taken', card } : { kind: 'failed', message: roomErrorMessage(error, SUBMIT_FAILED) }
}

export async function submitInterview(card: TurnGrillMeCard, answers: readonly SubmittedAnswer[]): Promise<SubmitOutcome> {
  const path = `/api/chat/messages/${encodeURIComponent(card.messageId)}/interviews/${encodeURIComponent(card.cardId)}`
  try {
    const answer = recordOf(await apiClient.patch<unknown>(path, { answers }))
    const locked = grillMeCardOfPart(answer?.card, card.messageId)
    if (!locked?.locked || typeof answer?.follow_up !== 'string') return { kind: 'failed', message: SUBMIT_FAILED }
    return { kind: 'locked', card: locked, followUp: answer.follow_up, note: answer.linked_write_skipped ? LINKED_WRITE_SKIPPED : null }
  } catch (error) {
    return refusalOf(error, card.messageId)
  }
}
