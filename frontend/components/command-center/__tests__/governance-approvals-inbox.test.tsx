/**
 * PRD-196 S1 (P2-15, governance I.1) — the Approvals inbox front door.
 *
 * A pending grant renders its Art.14 oversight tier + rationale + Grant/Deny
 * actions; Grant/Deny call the right mutation; a decided (granted) grant shows
 * Revoke, not Grant/Deny; a fully-decided (denied) grant is read-only.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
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
  approveMutate: vi.fn().mockResolvedValue({}),
  rejectMutate: vi.fn().mockResolvedValue({}),
  planMutate: vi.fn().mockResolvedValue({}),
}))

vi.mock('@/hooks/use-missions-api', () => ({
  useMissions: () => ({ data: { missions: mission.missions }, isLoading: false, isError: false }),
  useApproveMission: () => ({ isLoading: false, mutateAsync: mission.approveMutate }),
  useRejectMission: () => ({ isLoading: false, mutateAsync: mission.rejectMutate }),
  useUpdateMissionPlan: () => ({ isLoading: false, mutateAsync: mission.planMutate }),
}))

vi.mock('sonner', () => ({
  toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() },
}))

import { ApprovalsInbox } from '../governance/approvals-inbox'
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
    setMissions([])
    grantMutate.mockClear()
    denyMutate.mockClear()
    revokeMutate.mockClear()
  })

  it('renders a pending grant with oversight tier, rationale, and Grant/Deny actions', () => {
    setGrants([grant()])
    render(<ApprovalsInbox />)
    expect(screen.getByText(/Human approval required/)).toBeInTheDocument()
    expect(screen.getByText(/acts on a third-party system/)).toBeInTheDocument()
    expect(screen.getByRole('note', { name: /human oversight/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Grant/ })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Deny/ })).toBeInTheDocument()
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

  it('#1045: Grant and Deny are compact, at their own width, and the note is on theme tokens', () => {
    setGrants([grant()])
    render(<ApprovalsInbox />)
    for (const name of [/Grant/, /Deny/]) {
      const button = screen.getByRole('button', { name })
      expect(button.className).not.toContain('flex-1')
      expect(button).toHaveClass('h-8', 'text-xs')
    }
    const note = screen.getByRole('note', { name: /human oversight/i })
    expect(note).toHaveClass('bg-warning/10')
    expect(note.className).not.toMatch(/amber-50|amber-\d00/)
  })

  it('Grant and Deny call the right mutation with the grant id', () => {
    setGrants([grant({ id: 7 })])
    render(<ApprovalsInbox />)
    fireEvent.click(screen.getByRole('button', { name: /Grant/ }))
    expect(grantMutate).toHaveBeenCalledWith(7)
    fireEvent.click(screen.getByRole('button', { name: /Deny/ }))
    expect(denyMutate).toHaveBeenCalledWith(7)
  })

  it('a granted grant offers Revoke, not Grant/Deny', () => {
    setGrants([grant({ id: 9, status: 'granted' })])
    render(<ApprovalsInbox />)
    expect(screen.getByRole('button', { name: /Revoke/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^Grant$/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^Deny$/ })).not.toBeInTheDocument()
  })

  it('a denied grant is read-only (no action buttons)', () => {
    setGrants([grant({ id: 11, status: 'denied' })])
    render(<ApprovalsInbox />)
    expect(screen.queryByRole('button', { name: /Grant/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Deny/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Revoke/ })).not.toBeInTheDocument()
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
    expect(screen.getByRole('button', { name: /Grant/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^Approve$/ })).not.toBeInTheDocument()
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

  it("an expired card's 422 is toasted in the server's words, never 'granted'", async () => {
    grantMutate.mockRejectedValueOnce(Object.assign(new Error(EXPIRED), { status: 422 }))
    setGrants([grant(playbookCard)])
    render(<ApprovalsInbox />)

    fireEvent.click(screen.getByRole('button', { name: /Grant/ }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(EXPIRED))
    expect(toast.success).not.toHaveBeenCalled()
  })

  it('a failure with no words for the owner keeps the card\'s own line', async () => {
    grantMutate.mockRejectedValueOnce(Object.assign(new Error('Internal Server Error'), { status: 500 }))
    setGrants([grant(playbookCard)])
    render(<ApprovalsInbox />)

    fireEvent.click(screen.getByRole('button', { name: /Grant/ }))

    // PRD-292 §4.7: the card's own line names what it would have allowed, never the grant's row number.
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Could not allow: Gmail send'))
  })
})
