/** PRD-252 R1 — an approval row in Needs you opens the ticket at its approval, with Grant and Deny there. */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'

const pending = vi.hoisted(() => ({ grants: [] as unknown[], asked: [] as unknown[] }))

vi.mock('@/hooks/use-approval-grants', () => ({
  useApprovalGrants: (status?: string, kind?: string) => {
    pending.asked.push([status, kind])
    return { data: { grants: pending.grants } }
  },
}))
vi.mock('@/components/command-center/governance/approvals-inbox', () => ({
  GrantCard: ({ grant }: { grant: { reason: string } }) => <div>{grant.reason}</div>,
}))

import { TicketApprovals } from '../ticket-approvals'

afterEach(cleanup)

describe('TicketApprovals', () => {
  it("shows this ticket's pending approvals, the linked one marked, and no other ticket's", () => {
    pending.grants = [
      { id: 11, reason: 'Send the price list', subject_type: 'board_task', subject_id: '760' },
      // A gated call made from the ticket: its ticket is on the grant's owner (F091-E1).
      { id: 12, reason: 'Post to Instagram', subject_type: 'tool_call', subject_id: 'c-1', owner: { ticket: { id: 760 } } },
      { id: 13, reason: 'Another ticket', subject_type: 'board_task', subject_id: '7' },
    ]
    render(<TicketApprovals taskId="760" focusGrantId={12} />)

    expect(pending.asked).toContainEqual(['pending', 'approval'])
    expect(screen.getByText('Waiting for 2 approvals')).toBeInTheDocument()
    expect(screen.queryByText('Another ticket')).toBeNull()
    expect(screen.getByText('Post to Instagram').parentElement).toHaveAttribute('data-focused', 'true')
    expect(screen.getByText('Send the price list').parentElement).not.toHaveAttribute('data-focused')
  })

  it("leaves a grant the blocked reason names to the Blocked panel's Approve button", () => {
    pending.grants = [
      { id: 11, reason: 'Send the price list', subject_type: 'board_task', subject_id: '760' },
      { id: 12, reason: 'Post to Instagram', subject_type: 'board_task', subject_id: '760' },
    ]
    render(<TicketApprovals taskId="760" blockedReason="Awaiting human approval (grant #11): board task requires approval" />)

    expect(screen.queryByText('Send the price list')).toBeNull()      // shown once, in the Blocked panel
    expect(screen.getByText('Post to Instagram')).toBeInTheDocument()
  })

  it("leaves a change to sign to the ticket's Changes section (PRD-316)", () => {
    pending.grants = [{ id: 14, reason: 'Scale payments', subject_type: 'change_proposal', subject_id: 'c-1', owner: { ticket: { id: 760 } } }]
    const { container } = render(<TicketApprovals taskId="760" />)
    expect(container).toBeEmptyDOMElement()
  })

  // PRD-315 2.1: the server takes a late answer to a ticket's approval, and it may be all that releases the ticket.
  it('keeps one that was not answered in time, and says it is late', () => {
    pending.grants = [{ id: 11, reason: 'Send the price list', subject_type: 'board_task', subject_id: '760', stopped_waiting: 'expired' }]
    render(<TicketApprovals taskId="760" />)
    expect(screen.getByText('Not answered in time. You can still decide.')).toBeInTheDocument()
    expect(screen.queryByText('Waiting for your approval')).toBeNull()
    expect(screen.getByText('Send the price list')).toBeInTheDocument()
  })

  it('leaves out one whose ticket was cancelled or closed', () => {
    pending.grants = [{ id: 11, reason: 'Send the price list', subject_type: 'board_task', subject_id: '760', stopped_waiting: 'ticket_ended' }]
    const { container } = render(<TicketApprovals taskId="760" />)
    expect(container).toBeEmptyDOMElement()
  })

  it('renders nothing for a ticket with no pending approval', () => {
    pending.grants = [{ id: 13, reason: 'Another ticket', subject_type: 'board_task', subject_id: '7' }]
    const { container } = render(<TicketApprovals taskId="760" />)
    expect(container).toBeEmptyDOMElement()
  })
})
