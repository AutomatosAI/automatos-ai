/**
 * PRD-292 (owner's decision, 4 Dec 2026): members answer questions; approvals stay with owners, admins
 * and editors. A question card whose answer lets work run or changes the workspace (a held command, a
 * session's plan, a brand kit proposal) arrives with `answered_by_approvers: true`.
 *
 * A member reads such a card and gets no answer controls; on a plain card they get them. An editor gets
 * them on both; a viewer on neither.
 */
import type { ReactNode } from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { ApprovalGrant } from '@/lib/api-client'

type Role = 'owner' | 'admin' | 'editor' | 'member' | 'viewer'

const host = vi.hoisted(() => ({ role: 'member' as Role }))

vi.mock('@/components/workspace-provider', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/components/workspace-provider')>()),
  // As components/workspace-provider.tsx builds it: canEdit is false for a viewer only.
  useWorkspaceOptional: () => ({ workspace: { role: host.role }, isLoading: false, canEdit: host.role !== 'viewer' }),
}))
vi.mock('@/hooks/use-approval-grants', () => ({
  useAnswerQuestion: () => ({ mutateAsync: vi.fn(async () => ({})), isLoading: false }),
  useDenyApproval: () => ({ mutateAsync: vi.fn(async () => ({})), isLoading: false }),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: unknown; children: ReactNode }) => (
    <a href={String(href)} {...rest}>
      {children}
    </a>
  ),
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }))

import { QuestionCard } from '../question-card'

function card(answeredByApprovers: boolean): ApprovalGrant {
  return {
    id: 7, workspace_id: 'ws', subject_type: 'board_task', subject_id: '42', tool_name: null, risk_tier: null,
    agent_id: 9, status: 'pending', reason: null, estimated_cost_usd: null, requested_at: '2026-12-04T10:00:00Z',
    expires_at: null, granted_at: null, granted_by: null, revoked_at: null, revoked_by: null,
    kind: 'question', question_md: 'Allow `npm publish`?', options: ['Allow', 'Deny'], asked_by_agent_id: 9,
    answered_by_approvers: answeredByApprovers,
  }
}

function drawsControls(role: Role, answeredByApprovers: boolean): boolean {
  host.role = role
  render(<QuestionCard q={card(answeredByApprovers)} />)
  expect(screen.getByLabelText('Question')).toHaveTextContent('Allow npm publish?')
  return screen.queryByRole('group', { name: 'Answer options' }) !== null
}

afterEach(() => {
  cleanup()
  host.role = 'member'
})

describe('PRD-292 — approval-like question cards', () => {
  it('a member reads an approval-like card and gets no answer controls', () => {
    expect(drawsControls('member', true)).toBe(false)
    expect(screen.queryByRole('button', { name: /Dismiss/ })).toBeNull()
  })

  it('a member answers a plain card', () => {
    expect(drawsControls('member', false)).toBe(true)
    expect(screen.getByRole('button', { name: /Dismiss/ })).toBeInTheDocument()
  })

  it.each(['owner', 'admin', 'editor'] as const)('an %s answers an approval-like card', (role) => {
    expect(drawsControls(role, true)).toBe(true)
  })

  it.each([true, false])('a viewer answers no card (approval-like: %s)', (answeredByApprovers) => {
    expect(drawsControls('viewer', answeredByApprovers)).toBe(false)
  })
})
