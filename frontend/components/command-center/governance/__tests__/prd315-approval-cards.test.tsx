/**
 * PRD-315 7.1, 7.3: what an approval's card says.
 *
 * Every approval of a ticket was titled "An action" with the risk "unknown", and a watch's said "A Playbook run". A card
 * now leads with its ticket, its tool in words, or the Playbook or Mission it is about; then who asks and what each
 * answer does. A risk nobody set is left out. The store's keys and numbers are only under Details.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

import type { ListedGrant } from '@/lib/governance/approval-groups'

vi.mock('@/hooks/use-approval-grants', () => ({
  useGrantApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useDenyApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useRevokeApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { knownRisk, statusWord } from '@/lib/governance/approval-words'
import { refusedClickLine } from '@/lib/grant-outcome'
import { GrantCard } from '../grant-card'
import { answersDo, approvalLead, askedByLine, costLine, whyItWaits } from '../grant-words'

const TICKET = { id: 612, number: '#0612', title: 'Update the price list' }
const POLICY = 'Ask before a Mission runs, or a ticket an agent or a key filed'
const UNCLASSIFIED = 'Unclassified action: treated as requiring human approval.'

/** A ticket held by the approval policy: no tool, no risk (services/board_approval.py). */
function ticketApproval(overrides: Partial<ListedGrant> = {}): ListedGrant {
  return {
    id: 2911, workspace_id: 'ws', subject_type: 'board_task', subject_id: '612', tool_name: null, risk_tier: null,
    agent_id: 9, status: 'pending', reason: POLICY, estimated_cost_usd: '0.120194', requested_at: '2026-12-04T10:00:00Z',
    expires_at: null, granted_at: null, granted_by: null, revoked_at: null, revoked_by: null,
    oversight: { risk_class: 'unknown', tier: 'human_in_the_loop', rationale: UNCLASSIFIED, requires_approval: true },
    owner: { agent: { id: 9, name: 'Words' }, ticket: TICKET },
    ...overrides,
  }
}

/** One tool call held by its confirmation gate (modules/tools/execution/tool_grants.py). */
function toolApproval(overrides: Partial<ListedGrant> = {}): ListedGrant {
  return ticketApproval({
    subject_type: 'tool_call', subject_id: 'a1b2c3', tool_name: 'platform_create_agent', risk_tier: 'write',
    reason: "Confirmation required before running platform_create_agent on 'Scout': Create an agent",
    owner: { agent: { id: 9, name: 'Words' }, ticket: null },
    ...overrides,
  })
}

/** What Auto wants to do to work it watches (services/watch_rerun.py, services/watch_actions.py). */
function watchApproval(tool_name: string, owner: ListedGrant['owner']): ListedGrant {
  return ticketApproval({ subject_type: 'playbook_run', subject_id: 'exec-1', tool_name, agent_id: null, owner })
}

afterEach(cleanup)

describe('what an approval leads with', () => {
  it('a build somebody wants to promote: the app, and that a yes changes nothing by itself', () => {
    const details = { app_name: 'Orders', env_name: 'prod', commit_sha: 'd'.repeat(40) }
    const ask = ticketApproval({ subject_type: 'pdlc_promotion', subject_id: 'app-1', agent_id: null, owner: undefined, details })
    render(<GrantCard grant={ask} />)
    expect(approvalLead(ask)).toBe('Put Orders into prod')
    expect(screen.getByTestId('approval-effect')).toHaveTextContent('Nothing changes until somebody presses Promote.')
    expect(screen.queryByText(/an agent wants to do|and it runs/)).toBeNull()
  })

  it('a ticket: its number and title', () => {
    render(<GrantCard grant={ticketApproval()} />)
    expect(screen.getByTestId('approval-lead')).toHaveTextContent(/^#0612 Update the price list$/)
    expect(screen.getByText('Asked by Words')).toBeInTheDocument()
    expect(screen.getByTestId('approval-effect')).toHaveTextContent('Approve and Words starts work on it. Reject and the ticket ends as failed.')
    expect(screen.getByText(POLICY)).toBeInTheDocument()
    expect(screen.queryByText(/An action/)).not.toBeInTheDocument()
  })

  it('a tool: what it does, in words, and the ticket it is for beside who asks', () => {
    render(<GrantCard grant={toolApproval({ owner: { agent: { id: 9, name: 'Words' }, ticket: TICKET } })} />)
    expect(screen.getByTestId('approval-lead')).toHaveTextContent(/^Create an agent$/)
    expect(screen.getByText('Asked by Words · #0612 Update the price list')).toBeInTheDocument()
    expect(screen.getByTestId('approval-effect')).toHaveTextContent('Approve and it runs. Reject and it does not.')
  })

  it('a tool that carries another names the real one', () => {
    const wrapped = toolApproval({ tool_name: 'composio_execute', details: { params: { action: 'GMAIL_SEND_EMAIL' } } })
    expect(approvalLead(wrapped)).toBe('Gmail: send the email')
  })

  it('work Auto watches: what it would do, and the Playbook or the Mission by name', () => {
    const rerun = watchApproval('playbook_rerun', { agent: null, ticket: null, playbook: { id: 3, name: 'Morning digest' } })
    expect(approvalLead(rerun)).toBe('Run a Playbook again: Morning digest')
    expect(askedByLine(rerun)).toBe('Asked by Auto')
    const replan = watchApproval('watch_replan', { agent: null, ticket: null, mission: { id: 'm-1', goal: 'Open the second cafe' } })
    expect(approvalLead(replan)).toBe('Plan a Mission again: Open the second cafe')
    expect(answersDo(replan)).toBe('Approve and Auto makes this change. Reject and the Mission stays as it is.')
    // A server that does not send the name yet: the act alone.
    expect(approvalLead(watchApproval('playbook_rerun', null))).toBe('Run a Playbook again')
  })

  it('a server key that asked is named once, and its sentence is not said again as the reason', () => {
    const said = "A server key, 'Orders', asked for this. "
    const keys = toolApproval({ reason: `${said}Confirmation required before running platform_create_agent: Create an agent`, details: { asked_by: { said } } })
    expect(askedByLine(keys)).toBe("A server key, 'Orders', asked for this.")
    expect(whyItWaits(keys)).toBe('Confirmation required before running this: Create an agent')
  })
})

describe('what is left out, or only under Details', () => {
  it('a risk nobody set is not shown, as unknown or at all', () => {
    render(<GrantCard grant={ticketApproval()} />)
    expect(screen.queryByRole('note', { name: /human oversight/i })).not.toBeInTheDocument()
    expect(screen.queryByText(/unknown|Unclassified/i)).not.toBeInTheDocument()
    expect([knownRisk('unknown'), knownRisk(null), knownRisk(''), knownRisk('destructive')]).toEqual([null, null, null, 'destructive'])
  })

  it("the approval's number, the subject key and the tool's own name open under Details", () => {
    render(<GrantCard grant={toolApproval()} />)
    for (const raw of [/2911/, /tool_call/, /a1b2c3/, /platform_create_agent/]) expect(screen.queryByText(raw)).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Details' }))
    const details = screen.getByTestId('approval-details')
    for (const kept of ['2911', 'tool_call:a1b2c3', 'platform_create_agent', 'write', '$0.120194']) expect(details).toHaveTextContent(kept)
    fireEvent.click(screen.getByRole('button', { name: 'Hide details' }))
    expect(screen.queryByTestId('approval-details')).not.toBeInTheDocument()
  })

  it('a cost reads as money', () => {
    expect([costLine('0.120194'), costLine('0.0004'), costLine('0'), costLine(null)]).toEqual(['about $0.12', 'less than $0.01', null, null])
  })
})

describe('the words of a decision (7.3)', () => {
  it('a card is Approved or Rejected, a question Answered or Dismissed, never granted or denied', () => {
    expect([statusWord('granted'), statusWord('denied'), statusWord('revoked')]).toEqual(['Approved', 'Rejected', 'Revoked'])
    expect([statusWord('granted', 'question'), statusWord('denied', 'question')]).toEqual(['Answered', 'Dismissed'])
  })

  it('a click on one already decided says so in the same words', () => {
    const refused = (message: string) => refusedClickLine(Object.assign(new Error(message), { status: 422 }), 'fallback')
    expect(refused('Grant is not pending (status: denied)')).toBe('This was already rejected. Nothing changed.')
    expect(refused('This approval was already decided (status: granted); nothing ran again.')).toBe('This was already approved. Nothing changed.')
    expect(refused('This card expired at 05:12 on 15 Oct; nothing ran.')).toBe('This card expired at 05:12 on 15 Oct; nothing ran.')
  })
})
