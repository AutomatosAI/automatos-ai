/**
 * PRD-315 7.3: a held command's card says Approve and Reject, and sends the server the words it always read.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ApprovalGrant } from '@/lib/api-client'

const answer = vi.hoisted(() => vi.fn().mockResolvedValue({}))

vi.mock('@/hooks/use-approval-grants', () => ({
  useAnswerQuestion: () => ({ isLoading: false, mutateAsync: answer }),
  useDenyApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
}))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }))

import { QuestionCard } from '../question-card'

function question(options: string[], question_md: string): ApprovalGrant {
  return {
    id: 7, workspace_id: 'ws', subject_type: 'board_task', subject_id: '42', tool_name: null, risk_tier: null, agent_id: 9,
    status: 'pending', reason: null, estimated_cost_usd: null, requested_at: '2026-12-04T10:00:00Z', expires_at: null,
    granted_at: null, granted_by: null, revoked_at: null, revoked_by: null, kind: 'question', question_md, options,
    asked_by_agent_id: 9, answered_by_approvers: true,
  }
}

/** As services/cli_host_service.py session_hold_question writes it. */
const HELD = question(['allow', 'deny'], '**Allow this command in ticket #0042?**\n\nPublish the package.\n\nAnswer `allow` or `deny`.')

afterEach(() => {
  cleanup()
  answer.mockClear()
})

describe('a held command', () => {
  it('has Approve and Reject, and sends allow and deny', () => {
    render(<QuestionCard q={HELD} />)
    expect(screen.queryByRole('button', { name: /^(allow|deny)$/i })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Reject' }))
    expect(answer).toHaveBeenCalledWith({ grantId: 7, option: 'deny' })
    cleanup()
    render(<QuestionCard q={HELD} />)
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(answer).toHaveBeenLastCalledWith({ grantId: 7, option: 'allow' })
  })

  it('does not tell a person to type words its buttons do not have', () => {
    render(<QuestionCard q={HELD} />)
    expect(screen.getByLabelText('Question')).toHaveTextContent('Publish the package.')
    expect(screen.getByLabelText('Question')).not.toHaveTextContent('Answer allow or deny')
  })

  it.each([
    ['approve', 'allow'],
    [' Approve. ', 'allow'],
    ['approve only the ls, not the rm', 'approve only the ls, not the rm'],
    ['Approved by nobody yet', 'Approved by nobody yet'],
    ['no', 'no'],
  ])('sends "%s", typed in its box, as "%s"', (typed, sent) => {
    render(<QuestionCard q={HELD} />)
    fireEvent.click(screen.getByRole('button', { name: 'Answer in your own words instead' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Answer' }), { target: { value: typed } })
    fireEvent.click(screen.getByRole('button', { name: 'Answer' }))
    expect(answer).toHaveBeenCalledWith({ grantId: 7, answer_text: sent })
  })
})

describe('any other question', () => {
  it('keeps its own options and its own words', () => {
    render(<QuestionCard q={question(['Approve', 'Revise'], 'Save this brand kit?')} />)
    fireEvent.click(screen.getByRole('button', { name: 'Revise' }))
    expect(answer).toHaveBeenCalledWith({ grantId: 7, option: 'Revise' })
  })
})
