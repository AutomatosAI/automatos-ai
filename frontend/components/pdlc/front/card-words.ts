import type { PdlcChangeProof } from '@/lib/api/pdlc'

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

/** The words for the card this person is asked to answer. Only an approval is called one. */
export function cardWords(proof: PdlcChangeProof): CardWords {
  const asked = proof.in_words?.approve.card_id ?? null
  if (asked !== null && asked === proof.agreement?.pending_card?.card_id) return PLAN
  if (asked !== null && asked === proof.rounds?.escalation_card?.card_id) return TAKE_OVER
  return APPROVAL
}
