/**
 * PRD-315 2.1: the pending approvals, parted into the ones a person can still act on and the ones nobody waits for.
 *
 * An approval nobody answers in time stays `pending` in the store, and so does one whose ticket was cancelled or
 * closed. The server says which those are (`stopped_waiting`), by the rule Needs you counts with, so the inbox and
 * the Command Center show the same number. The browser's clock is never asked: a server that does not send the field
 * yet lists every pending approval as waiting, as before.
 */
import type { ApprovalGrant, GrantOwner } from '@/lib/api-client'

/** Why a pending approval waits for nobody: its time passed, or its ticket was cancelled or closed. */
export type StoppedWaiting = 'expired' | 'ticket_ended'

/** Whose job a card is. PRD-315 7.1: one Auto raised while it watches also names the Playbook or the Mission it is about. */
export interface ApprovalOwner extends GrantOwner {
  readonly playbook?: { readonly id: number; readonly name?: string | null } | null
  readonly mission?: { readonly id: string; readonly goal?: string | null } | null
}

/** A row of the approvals list. `stopped_waiting` is on a pending approval that waits for nobody, and on no other. */
export interface ListedGrant extends ApprovalGrant {
  readonly stopped_waiting?: StoppedWaiting | null
  readonly owner?: ApprovalOwner | null
}

export interface ApprovalGroups {
  /** What a person can still approve or reject. */
  readonly waiting: readonly ListedGrant[]
  /** What nobody waits for any more, newest first. */
  readonly expired: readonly ListedGrant[]
}

const PENDING = 'pending'
const QUESTION = 'question'

/** The most rows one read of the list answers (`GET /api/v1/approval-grants`): a full list may have left some out. */
export const GRANTS_PER_READ = 200

export function isOpenQuestion(grant: ApprovalGrant): boolean {
  return grant.status === PENDING && grant.kind === QUESTION
}

/** The pending approvals of `grants`. Questions are left out: they are answered in Questions, and counted there. */
export function groupApprovals(grants: readonly ListedGrant[]): ApprovalGroups {
  const pending = grants.filter((grant) => grant.status === PENDING && grant.kind !== QUESTION)
  return {
    waiting: pending.filter((grant) => !grant.stopped_waiting),
    expired: pending.filter((grant) => grant.stopped_waiting),
  }
}

/** `count` as shown: "200+" when the list it was counted from was full, so there may be more. */
export function countShown(count: number, listLength: number): string {
  return listLength >= GRANTS_PER_READ ? `${count}+` : String(count)
}
