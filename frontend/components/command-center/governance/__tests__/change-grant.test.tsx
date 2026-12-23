/** PRD-316 §5 — a change's card in the approvals inbox is read and signed, never approved with a click. */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ListedGrant } from '@/lib/governance/approval-groups'

const { deny } = vi.hoisted(() => ({ deny: vi.fn() }))
vi.mock('@/hooks/use-approval-grants', () => ({
  useGrantApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useDenyApproval: () => ({ isLoading: false, mutateAsync: deny }),
  useRevokeApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
}))
vi.mock('@/components/changes/change-reading', () => ({ ChangeReading: ({ changeId }: { changeId: string }) => <p>{`reading ${changeId}`}</p> }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { GrantCard } from '../grant-card'

const REASON = 'A change to acme/payments with scale-service, low risk'
const GRANT = {
  id: 77, workspace_id: 'ws', subject_type: 'change_proposal', subject_id: 'c-1', tool_name: null, risk_tier: 'external', agent_id: 12,
  status: 'pending', reason: REASON, estimated_cost_usd: null, requested_at: '2026-12-22T14:03:00Z', expires_at: null, granted_at: null,
  granted_by: null, revoked_at: null, revoked_by: null,
} as unknown as ListedGrant

afterEach(() => { cleanup(); vi.clearAllMocks() })

describe('a change to sign', () => {
  it('opens the change in place of Approve', () => {
    render(<GrantCard grant={GRANT} />)
    expect(screen.getByTestId('approval-lead')).toHaveTextContent(/^A change to your systems$/)
    expect(screen.queryByRole('button', { name: 'Approve' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Read and sign' })).toHaveAccessibleDescription('A change to your systems')
    fireEvent.click(screen.getByRole('button', { name: 'Read and sign' }))
    expect(screen.getByText('reading c-1')).toBeInTheDocument()
  })

  it('says that a signature approves it, and names the ticket it is for', () => {
    const ticket = { id: 612, number: '#0612', title: 'Errors since the release' }
    const grant = { ...GRANT, owner: { agent: { id: 12, name: 'Ops' }, ticket } } as ListedGrant
    render(<GrantCard grant={grant} />)
    expect(screen.getByTestId('approval-effect')).toHaveTextContent('Read and sign it to approve exactly that change. Reject and it is not made.')
    expect(screen.getByText('Asked by Ops · #0612 Errors since the release')).toBeInTheDocument()
  })

  it('can be rejected from the card', async () => {
    render(<GrantCard grant={GRANT} />)
    fireEvent.click(screen.getByRole('button', { name: 'Reject' }))
    await waitFor(() => expect(deny).toHaveBeenCalledWith(77))
  })

  it('leaves every other card its Approve button', () => {
    render(<GrantCard grant={{ ...GRANT, subject_type: 'tool_call' }} />)
    expect(screen.getByRole('button', { name: 'Approve' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Read and sign' })).toBeNull()
  })
})
