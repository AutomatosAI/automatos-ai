/**
 * PRD-196 S1 (P2-15, governance I.1) — the Approvals inbox front door.
 *
 * A pending approval renders its Art.14 oversight tier + rationale + Approve and
 * Reject; each calls the right mutation; an approved one shows Revoke instead; a
 * rejected one is read-only. The decided ones are folded (PRD-315 6.9), so the
 * tests that read one open the group first.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'
import type { ApprovalGrant } from '@/lib/api-client'

const { grantMutate, denyMutate, revokeMutate } = vi.hoisted(() => ({
  grantMutate: vi.fn().mockResolvedValue({}),
  denyMutate: vi.fn().mockResolvedValue({}),
  revokeMutate: vi.fn().mockResolvedValue({}),
}))

vi.mock('@/hooks/use-approval-grants', () => ({
  useApprovalGrants: vi.fn(),
  useGrantApproval: () => ({ isLoading: false, mutateAsync: grantMutate }),
  useDenyApproval: () => ({ isLoading: false, mutateAsync: denyMutate }),
  useRevokeApproval: () => ({ isLoading: false, mutateAsync: revokeMutate }),
}))

// PRD-200 S3: parked missions are the second pending source, composed from the
// state-filtered mission list.
const mission = vi.hoisted(() => ({
  missions: [] as any[],
  total: undefined as number | undefined,
  approveMutate: vi.fn().mockResolvedValue({}),
  rejectMutate: vi.fn().mockResolvedValue({}),
  planMutate: vi.fn().mockResolvedValue({}),
}))

vi.mock('@/hooks/use-missions-api', () => ({
  useMissions: () => ({ data: { missions: mission.missions, total: mission.total }, isLoading: false, isError: false }),
  useApproveMission: () => ({ isLoading: false, mutateAsync: mission.approveMutate }),
  useRejectMission: () => ({ isLoading: false, mutateAsync: mission.rejectMutate }),
  useUpdateMissionPlan: () => ({ isLoading: false, mutateAsync: mission.planMutate }),
}))

vi.mock('sonner', () => ({
  toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() },
}))

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: any) => <a href={String(href)} {...rest}>{children}</a>,
}))

import { ApprovalsInbox } from '../governance/approvals-inbox'
import { EXPIRED_PAGE } from '../governance/expired-approvals'
import { LIST_PAGE_SIZE } from '@/components/shared/fold/show-more'
import { GRANTS_PER_READ, type ListedGrant } from '@/lib/governance/approval-groups'
import { useApprovalGrants } from '@/hooks/use-approval-grants'
import { toast } from 'sonner'

const mockUse = vi.mocked(useApprovalGrants)

function grant(overrides?: Partial<ApprovalGrant>): ApprovalGrant {
  return {
    id: 1,
    workspace_id: 'ws',
    subject_type: 'board_task',
    subject_id: '42',
    tool_name: 'composio_gmail_send',
    risk_tier: 'external_side_effect',
    agent_id: null,
    status: 'pending',
    reason: 'external side-effect requires approval',
    estimated_cost_usd: '1.25',
    requested_at: '2026-07-11T10:00:00Z',
    expires_at: null,
    granted_at: null,
    granted_by: null,
    revoked_at: null,
    revoked_by: null,
    oversight: {
      risk_class: 'external_side_effect',
      tier: 'human_in_the_loop',
      rationale: 'External side-effect: acts on a third-party system. A human must approve before it runs.',
      requires_approval: true,
    },
    ...overrides,
  }
}

function setGrants(grants: ApprovalGrant[]) {
  mockUse.mockReturnValue({ data: { grants }, isLoading: false, isError: false } as any)
}

/** Opens the folded group of decided approvals (PRD-315 6.9). */
function openDecided() {
  fireEvent.click(screen.getByRole('button', { name: /^Decided, / }))
}

function setMissions(missions: any[]) {
  mission.missions = missions
}

function parkedMission(overrides?: Record<string, unknown>): any {
  return {
    id: 'm1',
    workspace_id: 'ws',
    goal: 'Draft the Q4 board memo',
    state: 'awaiting_approval',
    plan: { tasks: [{ sequence_number: 1, title: 'Research', agent_role: 'researcher' }] },
    config: { approval_estimated_cost_usd: 4.2 },
    token_budget_estimate: 12000,
    created_at: '2026-07-11T10:00:00Z',
    ...overrides,
  }
}

describe('ApprovalsInbox — PRD-196 S1', () => {
  beforeEach(() => {
    localStorage.clear()
    setMissions([])
    grantMutate.mockClear()
    denyMutate.mockClear()
    revokeMutate.mockClear()
  })

  it('renders a pending grant with oversight tier, rationale, and Approve and Reject', () => {
    setGrants([grant()])
    render(<ApprovalsInbox />)
    expect(screen.getByText(/Human approval required/)).toBeInTheDocument()
    expect(screen.getByText(/acts on a third-party system/)).toBeInTheDocument()
    expect(screen.getByRole('note', { name: /human oversight/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Approve' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reject' })).toBeInTheDocument()
  })

  // PRD-256 FX-008: the queue shows the same text as the chat card.
  it("shows a grant's question — what it approves — in place of the gate's reason", () => {
    const question_md = "Start a mission:\n- goal: Plan the spring menu\n- steps:\n  1. Price the oat milk"
    setGrants([grant({ question_md, reason: 'Confirmation required before running platform_create_mission' })])
    render(<ApprovalsInbox />)
    expect(screen.getByText(/goal: Plan the spring menu/)).toBeInTheDocument()
    expect(screen.getByText(/1\. Price the oat milk/)).toBeInTheDocument()
    expect(screen.queryByText(/Confirmation required before running/)).not.toBeInTheDocument()
  })

  it('#1045: Approve and Reject are compact, at their own width, and the note is on theme tokens', () => {
    setGrants([grant()])
    render(<ApprovalsInbox />)
    for (const name of ['Approve', 'Reject']) {
      const button = screen.getByRole('button', { name })
      expect(button.className).not.toContain('flex-1')
      expect(button).toHaveClass('h-8', 'text-xs')
    }
    const note = screen.getByRole('note', { name: /human oversight/i })
    expect(note).toHaveClass('bg-warning/10')
    expect(note.className).not.toMatch(/amber-50|amber-\d00/)
  })

  it('Approve and Reject call the right mutation with the grant id', () => {
    setGrants([grant({ id: 7 })])
    render(<ApprovalsInbox />)
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(grantMutate).toHaveBeenCalledWith(7)
    fireEvent.click(screen.getByRole('button', { name: 'Reject' }))
    expect(denyMutate).toHaveBeenCalledWith(7)
  })

  it('an approved one offers Revoke, not Approve and Reject', () => {
    setGrants([grant({ id: 9, status: 'granted' })])
    render(<ApprovalsInbox />)
    openDecided()
    expect(screen.getByRole('button', { name: /Revoke/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Approve' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reject' })).not.toBeInTheDocument()
  })

  it('a rejected one is read-only (no action buttons)', () => {
    setGrants([grant({ id: 11, status: 'denied' })])
    render(<ApprovalsInbox />)
    openDecided()
    expect(within(screen.getByTestId('decided-approvals')).getByTestId('approval-card')).toHaveTextContent('Rejected')
    expect(screen.queryByRole('button', { name: /Approve|Reject|Revoke/ })).not.toBeInTheDocument()
  })

  it('shows an honest empty state when nothing is pending', () => {
    setGrants([])
    render(<ApprovalsInbox />)
    expect(screen.getByText(/No approvals pending/)).toBeInTheDocument()
  })
})

describe('ApprovalsInbox — PRD-200 S3 parked missions', () => {
  beforeEach(() => {
    setGrants([])
    setMissions([])
    mission.approveMutate.mockClear()
    mission.rejectMutate.mockClear()
    mission.planMutate.mockClear()
  })

  it('surfaces an awaiting_approval mission in Pending with subject, cost, and approve/edit/reject', () => {
    setMissions([parkedMission()])
    render(<ApprovalsInbox />)
    expect(screen.getByText(/Draft the Q4 board memo/)).toBeInTheDocument()
    expect(screen.getByText(/est\. \$4\.20/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Approve/ })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Edit/ })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Reject/ })).toBeInTheDocument()
  })

  it('Approve and Reject call the mission APIs with the mission id', () => {
    setMissions([parkedMission({ id: 'm7' })])
    render(<ApprovalsInbox />)
    fireEvent.click(screen.getByRole('button', { name: /Approve/ }))
    expect(mission.approveMutate).toHaveBeenCalledWith({ id: 'm7', body: {} })
    fireEvent.click(screen.getByRole('button', { name: /Reject/ }))
    expect(mission.rejectMutate).toHaveBeenCalledWith(
      expect.objectContaining({ id: 'm7' }),
    )
  })

  it('Edit reveals the plan tasks and reassigning an agent PATCHes the plan', () => {
    setMissions([parkedMission({ id: 'm9' })])
    render(<ApprovalsInbox />)
    fireEvent.click(screen.getByRole('button', { name: /Edit/ }))
    const input = screen.getByRole('textbox', { name: /Agent for task 1/ })
    fireEvent.change(input, { target: { value: 'analyst' } })
    fireEvent.blur(input)
    expect(mission.planMutate).toHaveBeenCalledWith({
      id: 'm9',
      body: { task_edits: [{ sequence_number: 1, agent_role: 'analyst' }] },
    })
  })

  it('counts parked missions alongside grants in the Pending header', () => {
    setGrants([grant()])
    setMissions([parkedMission()])
    render(<ApprovalsInbox />)
    expect(screen.getByText('(2)')).toBeInTheDocument()
  })

  it('a missions-query with no parked plans leaves the grants inbox unchanged', () => {
    setGrants([grant()])
    setMissions([])
    render(<ApprovalsInbox />)
    expect(screen.getAllByRole('button', { name: 'Approve' })).toHaveLength(1)  // the approval's, and no Mission's
    expect(screen.queryByRole('button', { name: /Edit/ })).not.toBeInTheDocument()
  })
})

// P256-FIX-N17-3 (F439, night 17): #2607 was clicked 13 hours after it expired; the click ran nothing
// and said "no reason given". The /grant route now refuses it (422) and the card toasts its words.
describe('ApprovalsInbox — a refused click says why (P256-FIX-N17-3)', () => {
  const EXPIRED = 'This card expired at 05:12 on 15 Oct; nothing ran. Ask Auto again for a fresh card.'
  const playbookCard = { id: 2607, subject_type: 'tool_call', subject_id: 'platform_execute_playbook:abc' }

  beforeEach(() => {
    setMissions([])
    grantMutate.mockClear()
    vi.mocked(toast.error).mockClear()
    vi.mocked(toast.success).mockClear()
  })

  it("an expired card's 422 is toasted in the server's words, never 'approved'", async () => {
    grantMutate.mockRejectedValueOnce(Object.assign(new Error(EXPIRED), { status: 422 }))
    setGrants([grant(playbookCard)])
    render(<ApprovalsInbox />)

    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(EXPIRED))
    expect(toast.success).not.toHaveBeenCalled()
  })

  it('a failure with no words for the owner keeps the card\'s own line', async () => {
    grantMutate.mockRejectedValueOnce(Object.assign(new Error('Internal Server Error'), { status: 500 }))
    setGrants([grant(playbookCard)])
    render(<ApprovalsInbox />)

    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))

    // PRD-292 §4.7: the card's own line names what it would have allowed, never the grant's row number.
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Could not approve: Gmail: send'))
  })
})

// PRD-315 2.1: approvals nobody answered in time were listed as pending, with buttons to answer them, while the Command
// Center left them out of its number. They have their own closed group, and Pending holds what can still be answered.
describe('ApprovalsInbox: expired approvals (PRD-315 2.1)', () => {
  const lapsed = (id: number, overrides?: Partial<ListedGrant>): ListedGrant => ({
    ...grant({ id, tool_name: 'composio_calendar_create', expires_at: '2026-07-12T10:00:00Z' }),
    stopped_waiting: 'expired',
    ...overrides,
  })
  const expiredGroup = () => screen.getByTestId('expired-approvals')
  const rows = () => screen.queryAllByTestId('expired-approval')

  beforeEach(() => {
    localStorage.clear()
    setMissions([])
    mission.total = undefined
  })

  it('counts and offers Approve and Reject only for what a person can still act on', () => {
    setGrants([grant({ id: 1 }), lapsed(2), lapsed(3)])
    render(<ApprovalsInbox />)
    expect(screen.getByText('(1)')).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: 'Approve' })).toHaveLength(1)
    expect(screen.getAllByRole('button', { name: 'Reject' })).toHaveLength(1)
  })

  it('puts the expired ones in their own group, closed at first, with no way to answer them', () => {
    setGrants([lapsed(2), lapsed(3)])
    render(<ApprovalsInbox />)
    const header = within(expiredGroup()).getByRole('button', { name: 'Expired, 2' })
    expect(header).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByText(/No approvals pending/)).toBeInTheDocument()

    fireEvent.click(header)
    expect(rows()).toHaveLength(2)
    expect(rows()[0]).toHaveTextContent(/Calendar: create/)
    expect(rows()[0]).toHaveTextContent(/Expired 12 Jul/)
    expect(within(expiredGroup()).queryByRole('button', { name: /Approve|Reject/ })).not.toBeInTheDocument()
  })

  it('shows a first page of them, and more when asked', () => {
    setGrants(Array.from({ length: EXPIRED_PAGE + 3 }, (_, i) => lapsed(100 + i)))
    render(<ApprovalsInbox />)
    fireEvent.click(screen.getByRole('button', { name: `Expired, ${EXPIRED_PAGE + 3}` }))
    expect(rows()).toHaveLength(EXPIRED_PAGE)
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(rows()).toHaveLength(EXPIRED_PAGE + 3)
    expect(screen.queryByRole('button', { name: 'Show more' })).not.toBeInTheDocument()
  })

  it('links one to its ticket, and says when the ticket itself ended', () => {
    const owner = { agent: null, ticket: { id: 42, number: '#0042', title: 'Order the cups' } }
    setGrants([lapsed(2, { stopped_waiting: 'ticket_ended', owner })])
    render(<ApprovalsInbox />)
    fireEvent.click(screen.getByRole('button', { name: 'Expired, 1' }))
    expect(screen.getByRole('link', { name: 'Ticket #0042 · Order the cups' })).toHaveAttribute('href', '/command-center/board?task_id=42')
    expect(rows()[0]).toHaveTextContent('Its ticket was cancelled or closed')
  })

  it('says there may be more when the list it was sent is full', () => {
    setGrants([grant({ id: 1 }), ...Array.from({ length: GRANTS_PER_READ - 1 }, (_, i) => lapsed(100 + i))])
    render(<ApprovalsInbox />)
    expect(screen.getByRole('button', { name: `Expired, ${GRANTS_PER_READ - 1}+` })).toBeInTheDocument()
    expect(screen.getByText('(1)')).toBeInTheDocument()  // those still in time come first, so none was left out
  })

  it('lists every pending approval as before when the server does not say which expired', () => {
    setGrants([grant({ id: 1, expires_at: '2020-01-01T00:00:00Z' })])
    render(<ApprovalsInbox />)
    expect(screen.getByRole('button', { name: 'Approve' })).toBeInTheDocument()
    expect(screen.queryByTestId('expired-approvals')).not.toBeInTheDocument()
  })

  it('counts every mission waiting for its plan, also past the ones it drew', () => {
    setGrants([])
    setMissions([parkedMission()])
    mission.total = 120
    render(<ApprovalsInbox />)
    expect(screen.getByText('(120)')).toBeInTheDocument()
  })

  it('leaves a question to the Questions page, where it is answered and counted', () => {
    setGrants([grant({ id: 1 }), grant({ id: 4, kind: 'question', question_md: 'Which supplier?' })])
    render(<ApprovalsInbox />)
    expect(screen.getByText('(1)')).toBeInTheDocument()
    expect(screen.queryByText('Which supplier?')).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Answer them in Questions' })).toHaveAttribute('href', '/command-center/questions')
  })
})

// PRD-315 6.9: up to 200 decided approvals were drawn as full cards, one after another, under the pending ones.
describe('ApprovalsInbox: decided approvals (PRD-315 6.9)', () => {
  const decided = (count: number, status = 'granted') =>
    Array.from({ length: count }, (_, i) => grant({ id: 500 + i, status }))
  const group = () => screen.getByTestId('decided-approvals')
  const cards = () => within(group()).queryAllByTestId('approval-card')

  beforeEach(() => {
    localStorage.clear()
    setMissions([])
    mission.total = undefined
  })

  it('are folded with their number, closed at first', () => {
    setGrants([grant({ id: 1 }), ...decided(3)])
    render(<ApprovalsInbox />)
    const header = screen.getByRole('button', { name: 'Decided, 3' })
    expect(header).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('button', { name: 'Revoke' })).not.toBeInTheDocument()
    fireEvent.click(header)
    expect(screen.getAllByRole('button', { name: 'Revoke' })).toHaveLength(3)
  })

  it('open to a first page, and more when asked', () => {
    setGrants(decided(LIST_PAGE_SIZE + 4))
    render(<ApprovalsInbox />)
    openDecided()
    expect(cards()).toHaveLength(LIST_PAGE_SIZE)
    fireEvent.click(within(group()).getByRole('button', { name: 'Show more' }))
    expect(cards()).toHaveLength(LIST_PAGE_SIZE + 4)
  })

  it('are filtered by answer, in the words of the buttons', () => {
    setGrants([...decided(2), grant({ id: 900, status: 'denied' })])
    render(<ApprovalsInbox />)
    openDecided()
    const filter = screen.getByRole('combobox', { name: 'Show approvals by answer' })
    expect(within(filter).getAllByRole('option').map((option) => option.textContent)).toEqual(['All', 'Approved', 'Rejected', 'Revoked', 'Expired'])
    fireEvent.change(filter, { target: { value: 'denied' } })
    expect(cards()).toHaveLength(1)
    expect(cards()[0]).toHaveTextContent('Rejected')
    fireEvent.change(filter, { target: { value: 'revoked' } })
    expect(within(group()).getByText('None with this answer.')).toBeInTheDocument()
  })

  it('are not there at all when nothing was decided', () => {
    setGrants([grant({ id: 1 })])
    render(<ApprovalsInbox />)
    expect(screen.queryByTestId('decided-approvals')).not.toBeInTheDocument()
  })
})
