import type { PdlcChangeProof } from '@/lib/api/pdlc'
import { moreNeeded } from './plain-app'

/** What the open question on a change asks for, and what its two buttons and the page after them say. */
export interface CardWords {
  readonly yes: string
  readonly no: string
  readonly sureNo: string
  readonly saidYes: string
  readonly saidNo: string
}

const APPROVAL: CardWords = {
  yes: 'Approve', no: "Don't approve", sureNo: "Yes, don't approve", saidYes: 'Approved', saidNo: 'Not approved',
}
const PLAN: CardWords = {
  yes: 'Agree to the plan', no: "Don't agree", sureNo: "Yes, don't build it", saidYes: 'Plan agreed', saidNo: 'Plan turned down',
}
const TAKE_OVER: CardWords = {
  yes: 'Take over from here', no: 'Stop it', sureNo: 'Yes, stop it', saidYes: 'You have taken over', saidNo: 'Stopped',
}

const SAVED = 'Your approval is saved'

/** The words for the card this person is asked to answer. Only an approval is called one. */
export function cardWords(proof: PdlcChangeProof): CardWords {
  const asked = proof.in_words?.approve.card_id ?? null
  if (asked !== null && asked === proof.agreement?.pending_card?.card_id) return PLAN
  if (asked !== null && asked === proof.rounds?.escalation_card?.card_id) return TAKE_OVER
  return APPROVAL
}

/** Only an approval: agreeing to a plan, or taking the work over, says nothing about whether the change is safe. */
export function isApproval(proof: PdlcChangeProof): boolean {
  return cardWords(proof) === APPROVAL
}

/** What someone's yes did, as the page's title. `fresh`: the change as it is after it, or null when that is not known. */
export function yesTitle(before: PdlcChangeProof, fresh: PdlcChangeProof | null): string {
  const isLast = (before.in_words?.approve.still_needed ?? 0) <= 1
  if (isLast || !isApproval(before)) return cardWords(before).saidYes
  if (!fresh?.in_words) return SAVED
  const left = fresh.in_words.approve.still_needed
  return left > 0 ? `${SAVED}. ${moreNeeded(left)}` : APPROVAL.saidYes
}
