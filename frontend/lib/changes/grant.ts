/** PRD-316 §5 — which approval cards belong to a change. They are read and signed, never granted with a click. */
import type { ApprovalGrant } from '@/lib/api-client'

const CHANGE_SUBJECT = 'change_proposal'

export const isChangeGrant = (grant: Pick<ApprovalGrant, 'subject_type'>): boolean => grant.subject_type === CHANGE_SUBJECT
