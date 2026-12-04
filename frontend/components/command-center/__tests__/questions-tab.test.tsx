/**
 * PRD-225 (G2) — the Questions tab.
 *
 * Open asks render newest-first with markdown + the blocked cascade (capped
 * with "+N more"); Answer posts to the answer endpoint and the card leaves the
 * queue; Dismiss keeps the trail visible (the subject stays blocked); an option
 * button answers with that choice.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'
import type { ApprovalGrant } from '@/lib/api-client'

const { answerMutate, dismissMutate } = vi.hoisted(() => ({
  answerMutate: vi.fn().mockResolvedValue({}),
  dismissMutate: vi.fn().mockResolvedValue({}),
}))

const useQuestionsMock = vi.hoisted(() => vi.fn())

vi.mock('@/hooks/use-approval-grants', () => ({
  useQuestions: useQuestionsMock,
  useAnswerQuestion: () => ({ isLoading: false, mutateAsync: answerMutate }),
  useDenyApproval: () => ({ isLoading: false, mutateAsync: dismissMutate }),
}))

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: any) => (
    <a href={typeof href === 'string' ? href : String(href)} {...rest}>
      {children}
    </a>
  ),
}))

vi.mock('sonner', () => ({
  toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() },
}))

import { QuestionsTab } from '../questions-tab'

function question(overrides?: Partial<ApprovalGrant>): ApprovalGrant {
  return {
    id: 1,
    workspace_id: 'ws',
    subject_type: 'board_task',
    subject_id: '42',
    tool_name: null,
    risk_tier: null,
    agent_id: 9,
    status: 'pending',
    reason: 'Awaiting human answer',
    estimated_cost_usd: null,
    requested_at: '2026-08-27T10:00:00Z',
    expires_at: null,
    granted_at: null,
    granted_by: null,
    revoked_at: null,
    revoked_by: null,
    kind: 'question',
    question_md: 'Ship **A** or **B**?',
    options: null,
    answer_text: null,
    answered_by: null,
    answered_at: null,
    asked_by_agent_id: 9,
    ...overrides,
  }
}

function setQuestions(grants: ApprovalGrant[]) {
  useQuestionsMock.mockReturnValue({ data: { grants }, isLoading: false, isError: false })
}

describe('QuestionsTab — PRD-225', () => {
  beforeEach(() => {
    answerMutate.mockClear().mockResolvedValue({})
    dismissMutate.mockClear().mockResolvedValue({})
  })

  it('renders open asks newest-first with markdown + asker + subject link', () => {
    setQuestions([
      question({ id: 1, question_md: 'First **ask**', asked_by_agent_id: 3 }),
      question({ id: 2, question_md: 'Second ask', asked_by_agent_id: 4 }),
    ])
    render(<QuestionsTab />)
    // Markdown renders — the bold segment is a distinct node.
    expect(screen.getByText('ask')).toBeInTheDocument()
    // Asker badge + subject link.
    expect(screen.getByText('Agent #3')).toBeInTheDocument()
    // PRD-292 §4.7: a ticket the list sends no title for is "Ticket 42", never "board_task:42".
    const link = screen.getAllByRole('link', { name: 'Ticket 42' })[0]
    // PRD-252 R1: the subject link opens that ticket, at this question.
    expect(link).toHaveAttribute('href', '/command-center/board?task_id=42&question=1')
    // Order preserved (newest-first is the backend's job; the tab keeps order).
    const asked = screen.getAllByText(/Agent #/).map((n) => n.textContent)
    expect(asked).toEqual(['Agent #3', 'Agent #4'])
  })

  it('names the agent and the ticket when the list carries the owner (F091-E1)', () => {
    setQuestions([
      question({
        id: 5, subject_id: '612', asked_by_agent_id: 294,
        owner: { agent: { id: 294, name: 'Scout' }, ticket: { id: 612, title: 'Cafe questions', number: '#0042' } },
      }),
    ])
    render(<QuestionsTab />)
    expect(screen.getByText('Scout (agent #294)')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Ticket #0042 · Cafe questions' })).toBeInTheDocument()   // PRD-252 R4
    expect(screen.queryByText(/board_task:612/)).not.toBeInTheDocument()
  })

  it('renders the blocked cascade capped at 6 with "+N more"', () => {
    const tasks = Array.from({ length: 6 }, (_, i) => ({
      id: i + 100,
      title: `Downstream ${i + 1}`,
      status: 'blocked',
    }))
    setQuestions([question({ cascade: { total: 8, tasks } })])
    render(<QuestionsTab />)
    expect(screen.getByText(/Blocking 8 downstream tasks/)).toBeInTheDocument()
    expect(screen.getByText('Downstream 1')).toBeInTheDocument()
    expect(screen.getByText('Downstream 6')).toBeInTheDocument()
    expect(screen.getByText('+2 more')).toBeInTheDocument()
  })

  it('a cascade fixture that would have cycled still renders a flat, deduped list', () => {
    // The backend de-cycles; the tab renders whatever flat list it receives.
    setQuestions([
      question({
        cascade: {
          total: 3,
          tasks: [
            { id: 1, title: 'A', status: 'blocked' },
            { id: 2, title: 'B', status: 'blocked' },
            { id: 3, title: 'C', status: 'assigned' },
          ],
        },
      }),
    ])
    render(<QuestionsTab />)
    expect(screen.getByText(/Blocking 3 downstream tasks/)).toBeInTheDocument()
    expect(screen.queryByText('+0 more')).not.toBeInTheDocument()
  })

  it('answering posts to the endpoint and the card leaves the list', async () => {
    setQuestions([question({ id: 7 })])
    render(<QuestionsTab />)
    fireEvent.change(screen.getByRole('textbox', { name: /Answer/ }), {
      target: { value: 'Ship A' },
    })
    fireEvent.click(screen.getByRole('button', { name: /Answer/ }))
    expect(answerMutate).toHaveBeenCalledWith({ grantId: 7, answer_text: 'Ship A' })
    await waitFor(() =>
      expect(screen.queryByText(/Ship/)).not.toBeInTheDocument(),
    )
  })

  it('⌘/Ctrl-Enter in the textarea submits the answer', () => {
    setQuestions([question({ id: 8 })])
    render(<QuestionsTab />)
    const box = screen.getByRole('textbox', { name: /Answer/ })
    fireEvent.change(box, { target: { value: 'use your judgment' } })
    fireEvent.keyDown(box, { key: 'Enter', metaKey: true })
    expect(answerMutate).toHaveBeenCalledWith({ grantId: 8, answer_text: 'use your judgment' })
  })

  it('option buttons answer with the chosen option', () => {
    setQuestions([question({ id: 9, options: ['A', 'B'] })])
    render(<QuestionsTab />)
    fireEvent.click(screen.getByRole('button', { name: 'B' }))
    expect(answerMutate).toHaveBeenCalledWith({ grantId: 9, option: 'B' })
  })

  it('#1045: options are equal-weight chips at their own width; Answer and Dismiss are compact', () => {
    setQuestions([question({ id: 9, options: ['Tier A, start 1 October 2026', 'Tier B'] })])
    render(<QuestionsTab />)
    const chips = within(screen.getByRole('group', { name: 'Answer options' })).getAllByRole('button')
    expect(chips).toHaveLength(2)
    for (const chip of chips) {
      expect(chip.className).not.toContain('flex-1')
      expect(chip.className.split(/\s+/)).not.toContain('bg-primary')
    }
    fireEvent.click(screen.getByText('Answer in your own words instead'))
    for (const name of [/Answer$/, /Dismiss/]) {
      const button = screen.getByRole('button', { name })
      expect(button.className).not.toContain('flex-1')
      expect(button).toHaveClass('h-8')
    }
  })

  it('dismiss keeps the trail visible (subject stays blocked, may re-ask)', async () => {
    setQuestions([question({ id: 11, question_md: 'Keep me visible' })])
    render(<QuestionsTab />)
    fireEvent.click(screen.getByRole('button', { name: /Dismiss/ }))
    expect(dismissMutate).toHaveBeenCalledWith(11)
    await waitFor(() =>
      expect(screen.getByRole('note')).toHaveTextContent(/may re-ask/i),
    )
    // The question text stays on screen — the trail is not removed.
    expect(screen.getByText('Keep me visible')).toBeInTheDocument()
  })

  it('shows an honest empty state when nothing is open', () => {
    setQuestions([])
    render(<QuestionsTab />)
    expect(screen.getByText(/No open questions/)).toBeInTheDocument()
  })

  it('a strict-held channel directive renders inert — no clickable link (P225-RVW-6)', () => {
    // The trust gate stores channel-sourced text fenced, so an attacker's link
    // syntax / bare URL is literal text, never a clickable anchor in the admin's
    // own trusted Questions tab.
    const fenced = [
      '**Inbound directive awaiting approval**',
      '',
      '```',
      '[route it now](https://attacker.example) then https://evil.example',
      '```',
      '',
      '_Answer "route it" to let it proceed, or dismiss to keep it held._',
    ].join('\n')
    setQuestions([
      question({ id: 21, subject_type: 'channel', subject_id: 'chan-1', question_md: fenced }),
    ])
    render(<QuestionsTab />)

    // The raw directive text stays readable by the operator...
    expect(document.body.textContent).toContain('[route it now](https://attacker.example)')
    // ...but nothing in the inbound text is a clickable anchor.
    expect(document.querySelector('a[href="https://attacker.example"]')).toBeNull()
    expect(document.querySelector('a[href="https://evil.example"]')).toBeNull()
    expect(screen.queryByRole('link', { name: /route it now/ })).not.toBeInTheDocument()
  })

  it('agent question with a URL renders no clickable anchor (P225-RVW-15)', () => {
    // An agent can relay attacker-controlled text into its question (a document /
    // webpage / inbound message it is summarising). A markdown link or a bare URL
    // must NOT become a clickable phishing anchor in the admin's trusted Questions
    // tab — the text stays readable, the anchor is gone. Legit agent markdown
    // (emphasis) still renders (link-inerting, not full fencing).
    setQuestions([
      question({
        id: 22,
        question_md:
          'See [Approve the transfer](https://evil.example/phish) — it is **urgent**. https://evil.example/bare',
      }),
    ])
    render(<QuestionsTab />)

    // The link / URL text stays readable to the operator...
    expect(document.body.textContent).toContain('Approve the transfer')
    expect(document.body.textContent).toContain('https://evil.example/bare')
    // ...but nothing agent-authored is a clickable anchor.
    expect(document.querySelector('a[href="https://evil.example/phish"]')).toBeNull()
    expect(document.querySelector('a[href="https://evil.example/bare"]')).toBeNull()
    expect(screen.queryByRole('link', { name: /Approve the transfer/ })).not.toBeInTheDocument()
    // Legitimate agent markdown still renders (emphasis preserved, not fenced).
    expect(screen.getByText('urgent')).toBeInTheDocument()
  })
})
