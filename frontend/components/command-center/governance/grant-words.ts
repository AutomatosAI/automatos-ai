/**
 * PRD-292 §4.7 (D7), PRD-315 7.1: an approval or a question in plain words. An approval leads with what it is about
 * (its ticket, or the tool in words), then who asks, then what each answer does. The store's
 * `subject_type:subject_id` ("board_task:612"), a tool's raw name and a row number are only in the card's Details
 * (`approvalFacts`), which start closed.
 */
import type { ApprovalGrant } from '@/lib/api-client'
import { isChangeGrant } from '@/lib/changes/grant'
import type { ListedGrant } from '@/lib/governance/approval-groups'
import { approvalToolWords, knownRisk } from '@/lib/governance/approval-words'
import { ticketLabel } from '@/lib/grant-owner'

const BOARD_TASK = 'board_task'
const PLAYBOOK_RUN = 'playbook_run'
const QUESTION = 'question'
const PDLC_PROMOTION = 'pdlc_promotion'
const SMALLEST_COST = 0.01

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

/** What Auto wants to do to the work it watches, by the action's name (services/watch_rerun, services/watch_actions). */
const WATCH_ACTIONS: Readonly<Record<string, string>> = Object.freeze({
  playbook_rerun: 'Run a Playbook again',
  watch_replan: 'Plan a Mission again',
  watch_reassign: 'Give a Mission to another agent',
  watch_spawn_agent: 'Add an agent to a Mission',
})

/** "#0042 Cafe questions"; one with no number or no title as the owner line names it. */
function ticketLead(grant: Pick<ListedGrant, 'owner' | 'subject_type' | 'subject_id'>): string | null {
  const ticket = grant.owner?.ticket
  return ticket?.number && ticket.title ? `${ticket.number} ${ticket.title}` : grantSubject(grant)
}

/** An approval of the work Auto watches: what it would do, and the Playbook's name or the Mission's goal. */
function watchLead(grant: ListedGrant): string {
  const action = WATCH_ACTIONS[grant.tool_name ?? ''] ?? 'Change work Auto is watching'
  const name = grant.owner?.playbook?.name || grant.owner?.mission?.goal
  return name ? `${action}: ${name}` : action
}

/** A text the server put in the approval's details, or null. */
function detail(grant: ListedGrant, name: string): string | null {
  const value = grant.details?.[name]
  return typeof value === 'string' && value.trim() ? value.trim() : null
}

/** "Put Orders into prod": what somebody wants to do once this is approved. */
function promotionLead(grant: ListedGrant): string {
  return `Put ${detail(grant, 'app_name') ?? 'a build of an app'} into ${detail(grant, 'env_name') ?? 'an environment'}`
}

/** What the approval is about, said first: "Update a ticket", "#0042 Cafe questions", "Run a Playbook again: Digest". */
export function approvalLead(grant: ListedGrant): string {
  if (grant.kind === QUESTION) return ticketLead(grant) ?? 'A question'
  if (isChangeGrant(grant)) return 'A change to your systems'
  if (grant.subject_type === PLAYBOOK_RUN) return watchLead(grant)
  if (grant.subject_type === PDLC_PROMOTION) return promotionLead(grant)
  // `params` is the call itself: a tool that only carries another ("composio_execute") names the real one there.
  if (grant.tool_name) return approvalToolWords(grant.tool_name, grant.details?.params)
  return ticketLead(grant) ?? 'Something an agent wants to do'
}

/** The ticket a tool's approval belongs to; null when the lead already is the ticket, or there is none. */
export function approvalTicket(grant: ListedGrant): string | null {
  const ticket = grant.subject_type === PLAYBOOK_RUN ? null : ticketLead(grant)
  return ticket === approvalLead(grant) ? null : ticket
}

/** The words the server puts before a server key's ask: "A server key, 'Orders', asked for this." */
function keysWords(grant: Pick<ApprovalGrant, 'details'>): string {
  const asker = grant.details?.asked_by as { said?: unknown } | undefined
  return typeof asker?.said === 'string' ? asker.said : ''
}

/** Who asks: a server key, the agent by name, or Auto for the work it watches; null when nobody is named. */
export function askedByLine(grant: ListedGrant): string | null {
  const key = keysWords(grant).trim()
  if (key) return key
  const agent = grant.owner?.agent
  if (agent) return `Asked by ${agent.name || 'an agent'}`
  return grant.subject_type === PLAYBOOK_RUN ? 'Asked by Auto' : null
}

/** What each answer does, for an approval still to be decided. */
export function answersDo(grant: ListedGrant): string {
  // PRD-316: a signature approves a change, and a high-risk one can need a second person's.
  if (isChangeGrant(grant)) return 'Read and sign it to approve exactly that change. Reject and it is not made.'
  if (grant.subject_type === BOARD_TASK) {
    return `Approve and ${grant.owner?.agent?.name || 'its agent'} starts work on it. Reject and the ticket ends as failed.`
  }
  if (grant.subject_type === PDLC_PROMOTION) {
    return 'Approve and this one build may be promoted. Nothing changes until somebody presses Promote. Reject and it may not be.'
  }
  if (grant.owner?.mission) return 'Approve and Auto makes this change. Reject and the Mission stays as it is.'
  return 'Approve and it runs. Reject and it does not.'
}

/** Why it waits, in the server's words, without the tool's raw name or the sentence that names the key. */
export function whyItWaits(grant: ListedGrant): string | null {
  const reason = (grant.reason ?? '').replace(keysWords(grant), '').trim()
  if (!reason) return null
  return grant.tool_name ? reason.split(grant.tool_name).join('this') : reason
}

/** The estimate as a person reads money: "about $0.12", "less than $0.01"; null when none was worked out. */
export function costLine(estimate: string | null): string | null {
  const dollars = Number(estimate ?? '')
  if (!Number.isFinite(dollars) || dollars <= 0) return null
  return dollars < SMALLEST_COST ? `less than $${SMALLEST_COST}` : `about $${dollars.toFixed(2)}`
}

export interface ApprovalFact {
  readonly label: string
  readonly value: string
}

/** What only somebody looking into it needs: the approval's number, what the store calls it, and the tool's own name. */
export function approvalFacts(grant: ListedGrant): readonly ApprovalFact[] {
  const agent = grant.owner?.agent
  const facts: readonly (readonly [string, string | number | null | undefined])[] = [
    ['Approval number', grant.id],
    ['Covers', `${grant.subject_type}:${grant.subject_id}`],
    ['Tool', grant.tool_name],
    ['Agent number', agent?.id ?? grant.agent_id],
    ['Risk', knownRisk(grant.risk_tier)],
    ['Estimated cost', grant.estimated_cost_usd ? `$${grant.estimated_cost_usd}` : null],
    ['Reason given', grant.reason],
  ]
  return facts.flatMap(([label, value]) => (value === null || value === undefined || value === '' ? [] : [{ label, value: String(value) }]))
}

type Decision = 'granted' | 'denied' | 'revoked'

const DONE: Readonly<Record<Decision, string>> = Object.freeze({
  granted: 'Approved',
  denied: 'Rejected',
  revoked: 'No longer approved',
})

const VERB: Readonly<Record<Decision, string>> = Object.freeze({
  granted: 'approve',
  denied: 'reject',
  revoked: 'revoke',
})

/** What a decided click says: "Approved: Update a ticket (#0042 Cafe questions)". */
export function decisionLine(grant: ListedGrant, decision: Decision): string {
  const ticket = approvalTicket(grant)
  const line = `${DONE[decision]}: ${approvalLead(grant)}`
  return ticket ? `${line} (${ticket})` : line
}

/** What a failed click says when the server gave no words of its own: "Could not approve: Update a ticket". */
export function decisionFailedLine(grant: ListedGrant, decision: Decision): string {
  return `Could not ${VERB[decision]}: ${approvalLead(grant)}`
}

/** A card's time, as every card says one: "5 Oct, 09:30", or a dash when there is none. */
export function whenLabel(iso: string | null): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return '—'
  return d.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}
