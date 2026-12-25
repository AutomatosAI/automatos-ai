/**
 * PRD-252 R2 — a review is Reject (with the owner's words, required) or Approve
 * (with an optional note); a line above them says what approving does; both say what happened, and
 * why when they fail.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, cleanup } from '@testing-library/react'
import type { BoardTask } from '@/types/board'

const verdict = vi.hoisted(() => ({
  approve: { mutate: vi.fn(), isLoading: false },
  reject: { mutate: vi.fn(), isLoading: false },
}))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/hooks/use-board-tasks', () => ({
  useApproveTask: () => verdict.approve,
  useRejectTask: () => verdict.reject,
}))
vi.mock('sonner', () => ({ toast }))
vi.mock('next/link', () => ({ default: ({ href, children, ...rest }: any) => <a href={String(href)} {...rest}>{children}</a> }))

import { ReviewVerdict } from '../review-verdict'
import { approveEffect, approvedMessage } from '../approval-effect'

function ticket(over: Partial<BoardTask> = {}): BoardTask {
  return {
    id: '5', type: 'task', name: 'Welcome email', status: 'review', priority: 'medium', tags: [],
    review_mode: 'human', source_id: '5', assignee: { agent_id: 3, agent_name: 'Words' }, ...over,
  }
}

beforeEach(() => {
  verdict.approve.mutate.mockReset()
  verdict.reject.mutate.mockReset()
  toast.success.mockReset()
  toast.error.mockReset()
})
afterEach(cleanup)

describe('Reject', () => {
  it('needs the owner to say what is wrong, and sends those words', () => {
    render(<ReviewVerdict task={ticket()} onDecided={vi.fn()} />)
    fireEvent.click(screen.getByRole('button', { name: /Reject/ }))

    const sendBack = screen.getByRole('button', { name: 'Reject' })
    expect(sendBack).toBeDisabled()                     // night 1: Reject sent no note at all
    fireEvent.change(screen.getByRole('textbox', { name: /What's wrong\?/ }), { target: { value: '  Name the café.  ' } })
    expect(sendBack).toBeEnabled()
    fireEvent.click(sendBack)

    expect(verdict.reject.mutate).toHaveBeenCalledWith({ taskId: '5', feedback: 'Name the café.' }, expect.anything())
    expect(verdict.approve.mutate).not.toHaveBeenCalled()
  })

  it('says why when sending back fails', () => {
    verdict.reject.mutate.mockImplementation((_vars, opts) => opts.onError(new Error('Ticket #5 was already decided')))
    render(<ReviewVerdict task={ticket()} onDecided={vi.fn()} />)
    fireEvent.click(screen.getByRole('button', { name: /Reject/ }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Shorter.' } })
    fireEvent.click(screen.getByRole('button', { name: 'Reject' }))
    expect(toast.error).toHaveBeenCalledWith('Ticket #5 was already decided')
  })
})

describe('Approve', () => {
  it('says Approve and no more; its effect is the line above it, read with the button (PRD-315 7.3)', () => {
    const publish = { type: 'publish_blog', post_id: 'p1' }
    render(<ReviewVerdict task={ticket({ planning_data: { approval_action: publish } })} onDecided={vi.fn()} />)
    const effect = 'Approving publishes the blog post to the live site.'
    expect(screen.getByRole('button', { name: 'Approve' })).toHaveAccessibleDescription(effect)
    expect(screen.getByTestId('approve-effect')).toHaveTextContent(effect)
    expect(approveEffect(null)).toBe('Approving marks the ticket done. Nothing else runs.')
    expect(approveEffect({ type: 'create_blog', topic: 'Oat milk' })).toBe('Approving starts a blog post on "Oat milk".')
  })

  it('waits until the result is on screen, and says so; Reject does not', () => {
    const { rerender } = render(<ReviewVerdict task={ticket({ has_result: true })} onDecided={vi.fn()} />)
    const approve = screen.getByRole('button', { name: 'Approve' })
    expect(approve).toBeDisabled()
    expect(approve).toHaveAccessibleDescription('You can approve it once the result has loaded.')
    expect(screen.getByRole('button', { name: 'Reject' })).toBeEnabled()

    rerender(<ReviewVerdict task={ticket({ has_result: true, result: 'Dear guest' })} onDecided={vi.fn()} />)
    expect(approve).toBeEnabled()
    expect(approve).toHaveAccessibleDescription('Approving marks the ticket done. Nothing else runs.')
  })

  it('is one click without a note, and confirms what happened', () => {
    const onDecided = vi.fn()
    verdict.approve.mutate.mockImplementation((_vars, opts) => opts.onSuccess({ action_result: null }))
    render(<ReviewVerdict task={ticket({ number: '#0042' })} onDecided={onDecided} />)
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(verdict.approve.mutate).toHaveBeenCalledWith({ taskId: '5', note: undefined }, expect.anything())
    expect(toast.success).toHaveBeenCalledWith('Approved. Ticket #0042 is done.')   // PRD-252 R4: its number
    expect(onDecided).toHaveBeenCalled()
  })

  it('carries an optional note to keep on the ticket (F038)', () => {
    render(<ReviewVerdict task={ticket()} onDecided={vi.fn()} />)
    fireEvent.click(screen.getByRole('button', { name: /Add a note to the approval/ }))
    fireEvent.change(screen.getByRole('textbox', { name: /Note on the approval/ }), { target: { value: 'Send it Monday.' } })
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(verdict.approve.mutate).toHaveBeenCalledWith({ taskId: '5', note: 'Send it Monday.' }, expect.anything())
  })

  it('Ticket PR fields: approving sends back the pull request the ticket showed', () => {
    const pullRequest = { url: 'https://github.com/automatos-ai/automatos-ai/pull/1559', repository: 'automatos-ai/automatos-ai',
      number: 1559, branch: 'feat/x', commits: [], tested: null, at: '2026-11-18T09:30:00+00:00', merges_on_approve: true }
    render(<ReviewVerdict task={ticket({ pull_request: pullRequest })} onDecided={vi.fn()} />)
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(verdict.approve.mutate).toHaveBeenCalledWith(
      { taskId: '5', note: undefined, pullRequest: { url: pullRequest.url, at: pullRequest.at } }, expect.anything())
  })

  it('says why when the approval fails', () => {
    verdict.approve.mutate.mockImplementation((_vars, opts) => opts.onError(new Error('Approval action failed: planner unavailable')))
    render(<ReviewVerdict task={ticket()} onDecided={vi.fn()} />)
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(toast.error).toHaveBeenCalledWith('Approval action failed: planner unavailable')
  })

  it('confirms what an approval action did', () => {
    expect(approvedMessage({ action_result: { type: 'publish_blog', title: 'Oat milk' } }, '5')).toBe('Approved. "Oat milk" is published.')
    expect(approvedMessage({ action_result: { type: 'create_blog', topic: 'Oat milk' } }, '5')).toBe('Approved. The blog post on "Oat milk" has started.')
  })
})

describe('after three send-backs (D3)', () => {
  it('suggests talking it through with Auto', () => {
    render(<ReviewVerdict task={ticket({ times_sent_back: 3 })} onDecided={vi.fn()} />)
    expect(screen.getByTestId('discuss-hint')).toHaveTextContent('Sent back 3 times')
    expect(screen.getByText('Discuss with Auto →').closest('a')).toHaveAttribute('href', '/chat?ticket=5')
  })

  it('says nothing before that', () => {
    render(<ReviewVerdict task={ticket({ times_sent_back: 2 })} onDecided={vi.fn()} />)
    expect(screen.queryByTestId('discuss-hint')).toBeNull()
  })
})
