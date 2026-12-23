/**
 * PRD-315 2.23 and 2.24: a failed ticket reads as a done one does, and a ticket's times say what they are.
 *
 * A failed ticket opened to its error and Run Now alone, and one filed about a failure said the error in its title
 * too. "Duration" was the time since the start, however long ago the run ended, and "Created" was the day it started.
 * The viewer is the one both styles open (Studio's board-tab, Classic's board-view).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'

type Wrapped = { children?: ReactNode }

const host = vi.hoisted(() => ({ role: 'editor' }))

vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { role: host.role }, isLoading: false, canEdit: host.role !== 'viewer' }),
}))
vi.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: Wrapped & { open: boolean }) => (open ? <>{children}</> : null),
  DialogContent: ({ children }: Wrapped) => <div>{children}</div>,
  DialogHeader: ({ children }: Wrapped) => <div>{children}</div>,
  DialogTitle: ({ children }: Wrapped) => <h2>{children}</h2>,
  DialogDescription: ({ children }: Wrapped) => <div>{children}</div>,
}))
vi.mock('../ticket-questions', () => ({ TicketQuestions: () => null }))
vi.mock('../ticket-approvals', () => ({ TicketApprovals: () => null }))
vi.mock('@/components/changes/ticket-changes', () => ({ TicketChanges: () => null }))
vi.mock('../ticket-pull-request', () => ({ TicketPullRequestSection: () => null }))
vi.mock('../ticket-actions-bar', () => ({ TicketActionsBar: () => null, CancelledBanner: () => null }))
vi.mock('../task-deliverables-panel', () => ({ TaskDeliverablesPanel: () => null }))
vi.mock('../session-plan', () => ({ SessionPlanPanel: () => null }))
vi.mock('../review-verdict', () => ({ ReviewVerdict: () => null }))
vi.mock('../mission-verdict', () => ({ MissionVerdict: () => null }))
vi.mock('../use-live-task', () => ({ useLiveTask: (task: unknown) => task }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))
vi.mock('@/hooks/use-approval-grants', () => ({ useGrantApproval: () => ({ mutate: vi.fn(), isLoading: false }) }))
vi.mock('@/hooks/use-board-tasks', () => ({
  useUpdateTaskStatus: () => ({ mutate: vi.fn(), isLoading: false }),
  useRunTask: () => ({ mutate: vi.fn(), isLoading: false }),
}))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { BoardTaskViewer } from '../board-task-viewer'
import { runDuration } from '../ticket-parts'
import { viewerTitle } from '../ticket-title'
import type { BoardTask } from '@/types/board'

const ERROR = 'The model refused the request, so this stopped.'
const NOW = new Date('2026-06-10T12:00:00Z')

function ticket(over: Partial<BoardTask> = {}): BoardTask {
  return {
    id: '12', type: 'task', name: 'Price list for the cafe', status: 'failed', priority: 'medium', tags: [],
    review_mode: 'auto', source_id: '12', assignee: { agent_id: 7, agent_name: 'Words' },
    description: 'Write the autumn price list.', error_message: ERROR,
    created_at: '2026-06-01T12:00:00Z', started_at: '2026-06-08T12:00:00Z', completed_at: '2026-06-08T12:12:00Z',
    ...over,
  }
}

const open = (task: BoardTask) => render(<BoardTaskViewer task={task} open onOpenChange={vi.fn()} />)
/** A labelled fact's text: its label and its value. */
const fact = (box: string, label: string) => within(screen.getByTestId(box)).getByText(label).parentElement?.parentElement

beforeEach(() => {
  host.role = 'editor'
  vi.useFakeTimers({ now: NOW, toFake: ['Date'] })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('a failed ticket (PRD-315 2.23)', () => {
  it('shows what it was asked to do, its error once, what it made, its notes, and Run Now', () => {
    open(ticket({ result: 'Half of the list', runtime_ref: { session_notes: [{ note: 'Waited for the menu' }] } }))
    expect(screen.getByText('Ticket Failed')).toBeInTheDocument()
    expect(screen.getByText('Write the autumn price list.')).toBeInTheDocument()
    expect(screen.getAllByText(ERROR)).toHaveLength(1)
    expect(screen.getByText('Half of the list')).toBeInTheDocument()
    expect(screen.getByText('Waited for the menu')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Run Now/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Re-run Ticket/ })).not.toBeInTheDocument()  // the same thing, once
  })

  it('shows the draft it kept when the run made nothing', () => {
    open(ticket({ kept_draft: 'The first list' }))
    expect(screen.getByText('The first list')).toBeInTheDocument()
  })

  it('still says what it was asked to do when it gave no error', () => {
    open(ticket({ error_message: undefined }))
    expect(screen.getByText('Ticket Failed')).toBeInTheDocument()
    expect(screen.getByText('Write the autumn price list.')).toBeInTheDocument()
    expect(screen.queryByText('Error Details')).not.toBeInTheDocument()
  })

  it('a viewer reads all of it and starts nothing', () => {
    host.role = 'viewer'
    open(ticket())
    expect(screen.getByText('Write the autumn price list.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Run Now/ })).not.toBeInTheDocument()
  })

  it('does not say the error again in the title of a ticket named after it', () => {
    open(ticket({ name: `Review the morning check — ${ERROR}` }))
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent(/^Review the morning check$/)
    expect(screen.getAllByText(new RegExp(ERROR))).toHaveLength(1)
  })

  it('a title keeps every other ending', () => {
    const named = (name: string, over: Partial<BoardTask> = {}) => viewerTitle(ticket({ name, ...over }))
    expect(named('Price list — autumn and winter menus')).toBe('Price list — autumn and winter menus')
    expect(named('Price list — The model')).toBe('Price list — The model')
    expect(named(`Review — ${ERROR}`, { status: 'done' })).toBe(`Review — ${ERROR}`)
    expect(named(`Review — ${ERROR.slice(0, 30)}`)).toBe('Review')  // a long name is cut to length
  })
})

describe('the times on a ticket (PRD-315 2.24)', () => {
  it.each(['review', 'done', 'failed'] as const)('%s: Duration is start to finish, not the time since the start', (status) => {
    open(ticket({ status }))
    expect(fact('ticket-times', 'Duration')).toHaveTextContent('12 minutes')
    expect(fact('ticket-times', 'Created')).toHaveTextContent('Jun 1, 2026')
    expect(fact('ticket-times', 'Started')).toHaveTextContent('Jun 8')
  })

  it('while it runs it says how long it has run so far', () => {
    open(ticket({ status: 'in_progress', error_message: undefined, started_at: '2026-06-10T11:48:00Z', completed_at: undefined }))
    expect(screen.getByTestId('run-so-far')).toHaveTextContent('12 minutes so far')
    expect(screen.queryByText('Duration')).not.toBeInTheDocument()
  })

  it('Created is the day it was made, beside its due date, and Started is there only when it has', () => {
    open(ticket({ status: 'assigned', error_message: undefined, due_date: '2026-06-20T12:00:00Z', started_at: undefined, completed_at: undefined }))
    expect(fact('ticket-facts', 'Created')).toHaveTextContent('Jun 1, 2026')
    expect(fact('ticket-facts', 'Due Date')).toHaveTextContent('Jun 20, 2026')
    expect(screen.queryByText('Started')).not.toBeInTheDocument()
  })

  it('has no Duration when the finish belongs to an earlier run, or either end is unknown', () => {
    expect(runDuration({ started_at: '2026-06-08T12:00:00Z', completed_at: '2026-06-07T12:00:00Z' })).toBeNull()
    expect(runDuration({ started_at: '2026-06-08T12:00:00Z' })).toBeNull()
    expect(runDuration({ completed_at: '2026-06-08T12:00:00Z' })).toBeNull()
  })
})
