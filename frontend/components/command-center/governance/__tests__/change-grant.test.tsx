/** PRD-316 §5 — a change's card in the approvals inbox is read and signed, never granted with a click. */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ApprovalGrant } from '@/lib/api-client'

const { deny } = vi.hoisted(() => ({ deny: vi.fn() }))
vi.mock('@/hooks/use-approval-grants', () => ({
  useApprovalGrants: vi.fn(),
  useGrantApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useDenyApproval: () => ({ isLoading: false, mutateAsync: deny }),
  useRevokeApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-missions-api', () => ({
  useMissions: vi.fn(), useApproveMission: vi.fn(), useRejectMission: vi.fn(), useUpdateMissionPlan: vi.fn(),
}))
vi.mock('@/components/changes/change-reading', () => ({ ChangeReading: ({ changeId }: { changeId: string }) => <p>{`reading ${changeId}`}</p> }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { GrantCard } from '../approvals-inbox'

const REASON = 'A change to acme/payments with scale-service, low risk'
const GRANT = {
  id: 77, workspace_id: 'ws', subject_type: 'change_proposal', subject_id: 'c-1', tool_name: null, risk_tier: 'external', agent_id: 12,
  status: 'pending', reason: REASON, estimated_cost_usd: null, requested_at: '2026-12-22T14:03:00Z', expires_at: null, granted_at: null,
  granted_by: null, revoked_at: null, revoked_by: null,
} as unknown as ApprovalGrant

afterEach(() => { cleanup(); vi.clearAllMocks() })

describe('a change to sign', () => {
  it('opens the change in place of Grant', () => {
    render(<GrantCard grant={GRANT} />)
    expect(screen.getByText('A change to your systems')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Grant' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Read and sign' }))
    expect(screen.getByText('reading c-1')).toBeInTheDocument()
  })

  it('can be declined from the card', async () => {
    render(<GrantCard grant={GRANT} />)
    fireEvent.click(screen.getByRole('button', { name: 'Deny' }))
    await waitFor(() => expect(deny).toHaveBeenCalledWith(77))
  })

  it('leaves every other card its Grant button', () => {
    render(<GrantCard grant={{ ...GRANT, subject_type: 'tool_call' }} />)
    expect(screen.getByRole('button', { name: 'Grant' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Read and sign' })).toBeNull()
  })
})
