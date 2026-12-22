/**
 * PRD-292 §4.7 (D7) — a grant or a question in plain words: what it allows and the ticket it belongs to, never the
 * store's `subject_type:subject_id` ("board_task:612") or its row number ("Grant 12 granted").
 */
import type { ApprovalGrant } from '@/lib/api-client'
import { isChangeGrant } from '@/lib/changes/grant'
import { ticketLabel } from '@/lib/grant-owner'

const BOARD_TASK = 'board_task'
const PLAYBOOK_RUN = 'playbook_run'

/** Prefixes a tool's name carries for the platform, not for a person ("platform_update_task_status"). */
const TOOL_PREFIXES = /^(platform|composio)_/i

/**
 * What the grant is about, for a person: its ticket by number and title (lib/grant-owner ticketLabel), a ticket the
 * owner line does not name by its id ("Ticket 612", no '#': a '#' means a number), "A Playbook run", or null when the
 * subject is nothing a person would know by name (a tool call's hash).
 */
export function grantSubject(grant: Pick<ApprovalGrant, 'owner' | 'subject_type' | 'subject_id'>): string | null {
  const named = ticketLabel(grant.owner)
  if (named) return named
  if (grant.subject_type === BOARD_TASK && grant.subject_id) return `Ticket ${grant.subject_id}`
  if (grant.subject_type === PLAYBOOK_RUN) return 'A Playbook run'
  return null
}

/** What the grant lets happen: the tool it allows, in words ("Update task status"), else what kind of card it is. */
export function grantAction(grant: Pick<ApprovalGrant, 'tool_name' | 'kind' | 'subject_type'>): string {
  if (isChangeGrant(grant)) return 'A change to your systems'
  const tool = (grant.tool_name ?? '').replace(TOOL_PREFIXES, '').replace(/_/g, ' ').trim().toLowerCase()
  if (tool) return tool.charAt(0).toUpperCase() + tool.slice(1)
  return grant.kind === 'question' ? 'An answer' : 'An action'
}

type Decision = 'granted' | 'denied' | 'revoked'

const DONE: Readonly<Record<Decision, string>> = Object.freeze({
  granted: 'Allowed',
  denied: 'Denied',
  revoked: 'No longer allowed',
})

const VERB: Readonly<Record<Decision, string>> = Object.freeze({
  granted: 'allow',
  denied: 'deny',
  revoked: 'revoke',
})

function withSubject(line: string, grant: ApprovalGrant): string {
  const subject = grantSubject(grant)
  return subject ? `${line} (${subject})` : line
}

/** What a decided click says: "Allowed: Gmail send (Ticket #0042 · Cafe questions)". */
export function decisionLine(grant: ApprovalGrant, decision: Decision): string {
  return withSubject(`${DONE[decision]}: ${grantAction(grant)}`, grant)
}

/** What a failed click says when the server gave no words of its own: "Could not allow: Gmail send". */
export function decisionFailedLine(grant: ApprovalGrant, decision: Decision): string {
  return `Could not ${VERB[decision]}: ${grantAction(grant)}`
}

/** A card's time, as every card says one: "5 Oct, 09:30", or a dash when there is none. */
export function whenLabel(iso: string | null): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return '—'
  return d.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}
