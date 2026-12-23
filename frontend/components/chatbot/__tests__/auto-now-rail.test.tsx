/**
 * PRD-244 D5 — "Auto now" on fake hook data: with one open question, one due
 * watch and one running agent the rail shows three honest rows, each opening
 * the thing itself (PRD-252 R1: the agent's ticket, the question inside its
 * ticket); with nothing, it says so; answering sends the grant id and the
 * option or text. PRD-315 5.4: what needs the person is counted once.
 */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { render, screen, cleanup, fireEvent, waitFor, within } from '@testing-library/react'

const data = vi.hoisted(() => ({
  stats: { data: undefined as any, isLoading: false },
  fleet: { data: undefined as any, isLoading: false },
  questions: { data: undefined as any, isLoading: false },
  watches: { data: undefined as any, isLoading: false },
  needsYou: { data: undefined as any, isLoading: false },
  answer: { mutateAsync: vi.fn(async () => ({})), isLoading: false },
}))
vi.mock('@/hooks/use-activity-api', () => ({ useActivityStats: () => data.stats }))
vi.mock('@/hooks/use-agent-api', () => ({ useFleetState: () => data.fleet }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: () => data.questions, useAnswerQuestion: () => data.answer }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: () => data.watches }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => data.needsYou }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { AutoNowRail, questionPreview } from '@/components/chatbot/auto-now-rail'
import { AutoNowPill } from '@/components/chatbot/auto-now-pill'

const question = (over: Partial<Record<string, unknown>> = {}) => ({
  id: 41, kind: 'question', status: 'pending', subject_type: 'board_task', subject_id: '7',
  question_md: '## Which vendor?\nPick one.', options: null, asked_by_agent_id: 3, requested_at: '2026-09-17T10:00:00Z', ...over,
})

beforeEach(() => {
  data.stats.data = undefined; data.fleet.data = undefined; data.questions.data = undefined; data.watches.data = undefined; data.needsYou.data = undefined
  data.answer.mutateAsync.mockClear()
})
afterEach(cleanup)

describe('AutoNowRail', () => {
  it('with nothing on the floor, every section says so and fabricates no count', () => {
    render(<AutoNowRail />)
    expect(screen.getByText('No one is working right now.')).toBeInTheDocument()
    expect(screen.getByText('Nothing waiting on you.')).toBeInTheDocument()
    expect(screen.getByText('Nothing being watched.')).toBeInTheDocument()
    expect(screen.getByText('Nothing needs you.')).toBeInTheDocument()
    expect(screen.getAllByText('—')).toHaveLength(3) // working, agents, queue
  })

  it('with one running agent, one open question, one due watch and one thing waiting, shows honest rows that open their items', () => {
    data.stats.data = { working_now: 1, agents_active: 2, tasks_in_queue: 3, needs_attention: 1 }
    data.fleet.data = { agents: [
      { agent_id: 9, name: 'OPS', current: { kind: 'board_task', id: 1, title: 'Draft the Q3 vendor email', since: '2026-09-17T09:00:00Z' } },
      { agent_id: 4, name: 'IDLE', current: null },
    ] }
    data.questions.data = { grants: [question()] }
    data.watches.data = { watches: [{ id: 'w1', title: 'Invoice run', next_check_at: '2026-09-17T16:00:00Z' }] }
    data.needsYou.data = { total: 1, counts: { review: 0, question: 1, approval: 0, failed: 0 } }
    render(<AutoNowRail />)
    // PRD-292 §4.1: each link is a Command Center section's own address.
    expect(screen.getByText('OPS').closest('a')).toHaveAttribute('href', '/command-center/board?task_id=1')
    expect(screen.getByText('Draft the Q3 vendor email')).toBeInTheDocument()
    expect(screen.queryByText('IDLE')).toBeNull()
    expect(screen.getByText('Which vendor?').closest('a')).toHaveAttribute('href', '/command-center/board?task_id=7&question=41')
    expect(screen.getByText('Invoice run').closest('a')).toHaveAttribute('href', '/command-center/watchlist')
    // PRD-252 R5: the one Needs-you number, opening the widget that lists it (Summary is the page itself).
    expect(screen.getByText('1 waiting for you').closest('a')).toHaveAttribute('href', '/command-center')
    expect(screen.getByText('1 question')).toBeInTheDocument()
    expect(screen.getByText('3')).toBeInTheDocument() // queue stat
  })

  it('counts what needs you once, first in the panel: no tile and no heading repeats it (PRD-315 5.4)', () => {
    data.stats.data = { working_now: 1, agents_active: 2, tasks_in_queue: 3, needs_attention: 7 }
    data.needsYou.data = { total: 7, counts: { review: 0, question: 0, approval: 0, stuck: 7, failed: 0 } }
    render(<AutoNowRail />)
    const rail = screen.getByLabelText('Auto now')
    const headings = Array.from(rail.querySelectorAll('section'), (section) => section.firstElementChild?.textContent)
    expect(headings.map((text) => text?.replace('All →', ''))).toEqual(['Needs you', 'Working now', 'Questions', 'Watchlist'])
    expect(within(rail).getAllByText(/waiting for you|needs you|attention/i).map((el) => el.textContent)).toEqual(['Needs you', '7 waiting for you'])
    expect(within(rail).queryByText('7')).toBeNull()
  })

  it('answers inline — an option sends the option, free text sends answer_text, with the grant id', async () => {
    data.questions.data = { grants: [question({ options: ['Acme', 'Globex'] }), question({ id: 42, options: null, question_md: 'Budget?' })] }
    render(<AutoNowRail />)
    fireEvent.click(screen.getByRole('button', { name: 'Globex' }))
    await waitFor(() => expect(data.answer.mutateAsync).toHaveBeenCalledWith({ grantId: 41, option: 'Globex' }))
    fireEvent.change(screen.getByLabelText('Answer'), { target: { value: '5k' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
    await waitFor(() => expect(data.answer.mutateAsync).toHaveBeenCalledWith({ grantId: 42, answer_text: '5k' }))
  })

  it('strips markdown for the one-line preview', () => {
    expect(questionPreview('## **Which** _vendor_?\nmore')).toBe('Which vendor?')
    expect(questionPreview(null)).toBe('')
  })
})

describe('AutoNowPill', () => {
  it('carries the one Needs-you number (PRD-252 R5) and toggles the rail', () => {
    data.questions.data = { grants: [question(), question({ id: 2 })] }
    data.needsYou.data = { total: 6, counts: { review: 1, question: 2, approval: 0, stuck: 2, failed: 1 } }
    const onToggle = vi.fn()
    render(<AutoNowPill open={false} onToggle={onToggle} />)
    const btn = screen.getByRole('button', { name: 'Show Auto now rail' })
    expect(btn).toHaveAttribute('title', 'Auto now · needs you: 1 in review · 2 questions · 2 stuck · 1 failed')
    expect(screen.getByText('6')).toBeInTheDocument()
    fireEvent.click(btn)
    expect(onToggle).toHaveBeenCalled()
  })

  it('says no number while the panel is open, for the panel says it itself (PRD-315 5.4)', () => {
    data.needsYou.data = { total: 6, counts: { review: 1, question: 2, approval: 0, stuck: 2, failed: 1 } }
    render(<AutoNowPill open onToggle={vi.fn()} />)
    const button = screen.getByRole('button', { name: 'Hide Auto now rail' })
    expect(button).toHaveTextContent(/^Auto now$/)
    expect(button).toHaveAttribute('title', 'Auto now')
  })
})
