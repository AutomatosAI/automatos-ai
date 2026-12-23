/**
 * PRD-292 §4.10 (US-208, D11) — a viewer opens any ticket and reads it, but its viewer draws nothing that changes it.
 *
 * Blocked: an editor gets Approve, with Move to In Progress and Run Now under "Other ways" (PRD-315 7.3); a viewer reads that the ticket waits for an
 * approval, with the link to Governance. Review: the verdict is an editor's. Done: Re-run is an editor's. The actions
 * row keeps Discuss for everyone and drops Assign and Cancel for a viewer; a pull request's Remove is an editor's.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import type { BoardTask } from '@/types/board'
import { sectionHref } from '@/lib/command-center/sections'
import { REMOVE_PULL_REQUEST, pullRequestOf, type TicketPullRequest } from '@/lib/ticket-pull-request'

type Role = 'owner' | 'editor' | 'viewer'
type WorkspaceState = { workspace: { role: Role }; isLoading: boolean; canEdit: boolean } | null
type Wrapped = { children?: ReactNode }

const host = vi.hoisted(() => ({ state: null as WorkspaceState }))

vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => host.state }))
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
vi.mock('../task-deliverables-panel', () => ({ TaskDeliverablesPanel: () => null }))
vi.mock('../session-plan', () => ({ SessionPlanPanel: () => null }))
vi.mock('../review-verdict', () => ({ ReviewVerdict: () => <div data-testid="review-verdict" /> }))
vi.mock('../mission-verdict', () => ({ MissionVerdict: () => <div data-testid="mission-verdict" /> }))
vi.mock('../use-live-task', () => ({ useLiveTask: (task: BoardTask | null) => task }))
vi.mock('../card-knowledge-button', () => ({ CardKnowledgeButton: () => null, offersKnowledge: () => false }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))
vi.mock('@/hooks/use-approval-grants', () => ({ useGrantApproval: () => ({ mutate: vi.fn(), isLoading: false }) }))
vi.mock('@/hooks/use-board-tasks', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-board-tasks')>()),
  useUpdateTaskStatus: () => ({ mutate: vi.fn(), isLoading: false }),
  useRunTask: () => ({ mutate: vi.fn(), isLoading: false }),
  useRemovePullRequest: () => ({ mutateAsync: vi.fn(), isLoading: false }),
}))
vi.mock('@/hooks/use-board-tasks-api', () => ({
  useUpdateTask: () => ({ mutate: vi.fn(), isLoading: false }),
  useCancelTask: () => ({ mutate: vi.fn(), isLoading: false }),
}))
vi.mock('@/hooks/use-agent-api', () => ({ useAssignableAgents: () => ({ data: [{ id: 7, name: 'Words' }] }) }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: unknown; children: ReactNode }) => <a href={String(href)} {...rest}>{children}</a>,
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { BoardTaskViewer } from '../board-task-viewer'
import { TicketActionsBar } from '../ticket-actions-bar'
import { TicketPullRequestSection } from '../ticket-pull-request'

const HELD = "Awaiting human approval (grant #42): board task requires approval under 'always_ask' policy"

function ticket(over: Partial<BoardTask> = {}): BoardTask {
  return {
    id: '1139', type: 'task', name: 'Price list for Tidewater', status: 'inbox', priority: 'medium', tags: [],
    review_mode: 'auto', source_id: '1139', assignee: { agent_id: 7, agent_name: 'Words' }, ...over,
  }
}

function as(role: Role): WorkspaceState {
  return { workspace: { role }, isLoading: false, canEdit: role !== 'viewer' }
}

function open(task: BoardTask) {
  return render(<BoardTaskViewer task={task} open onOpenChange={vi.fn()} />)
}

const PULL_REQUEST = pullRequestOf({ url: 'https://github.com/example/repo/pull/12', number: 12, branch: 'feat/x' }) as TicketPullRequest

afterEach(() => {
  cleanup()
  host.state = null
})

describe('a blocked ticket held for an approval', () => {
  it('an editor reads "Waiting for your approval" and gets Approve, and the other two under "Other ways"', async () => {
    host.state = as('editor')
    open(ticket({ status: 'blocked', blocked_reason: HELD }))
    expect(screen.getByTestId('blocked-banner')).toHaveTextContent('Waiting for your approval')
    expect(screen.getByTestId('blocked-banner')).not.toHaveTextContent('grant #42')
    expect(screen.getByRole('button', { name: 'Approve' })).toBeInTheDocument()
    fireEvent.keyDown(screen.getByRole('button', { name: 'Other ways' }), { key: 'Enter' })
    expect(await screen.findByRole('menuitem', { name: /^Move to In Progress/ })).toHaveTextContent('Counts as your approval')
    expect(screen.getByRole('menuitem', { name: /^Run Now/ })).toHaveTextContent('Counts as your approval')
  })

  it('a viewer reads that it waits for an approval, with the link to Governance, and no control', () => {
    host.state = as('viewer')
    open(ticket({ status: 'blocked', blocked_reason: HELD }))
    expect(screen.getByTestId('blocked-banner')).toHaveTextContent('Waiting for an approval')
    for (const name of ['Approve', 'Other ways', 'Move to In Progress', /Run Now/]) {
      expect(screen.queryByRole('button', { name })).not.toBeInTheDocument()
    }
    expect(screen.queryByText(/counts as your approval/i)).not.toBeInTheDocument()
    expect(screen.getByText('Open Command Center → Governance').closest('a')).toHaveAttribute('href', sectionHref('governance'))
  })
})

describe('review and done', () => {
  it('the review verdict is drawn for an editor, not for a viewer', () => {
    host.state = as('editor')
    open(ticket({ status: 'review', result: 'The price list.' }))
    expect(screen.getByTestId('review-verdict')).toBeInTheDocument()
    cleanup()
    host.state = as('viewer')
    open(ticket({ status: 'review', result: 'The price list.' }))
    expect(screen.getByTestId('review-banner')).toBeInTheDocument()
    expect(screen.queryByTestId('review-verdict')).not.toBeInTheDocument()
  })

  it('Re-run Ticket is drawn for an editor, not for a viewer', () => {
    host.state = as('editor')
    open(ticket({ status: 'done', completed_at: '2026-12-04T10:00:00Z' }))
    expect(screen.getByRole('button', { name: /Re-run Ticket/ })).toBeInTheDocument()
    cleanup()
    host.state = as('viewer')
    open(ticket({ status: 'done', completed_at: '2026-12-04T10:00:00Z' }))
    expect(screen.queryByRole('button', { name: /Re-run Ticket/ })).not.toBeInTheDocument()
  })
})

describe('the actions row and the pull request', () => {
  it('an editor can assign and cancel; a viewer keeps Discuss and loses both', () => {
    host.state = as('editor')
    render(<TicketActionsBar task={ticket()} />)
    expect(screen.getByRole('combobox', { name: 'Assign to an agent' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Cancel ticket/ })).toBeInTheDocument()
    cleanup()
    host.state = as('viewer')
    render(<TicketActionsBar task={ticket()} />)
    expect(screen.getByTestId('discuss-ticket')).toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'Assign to an agent' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Cancel ticket/ })).not.toBeInTheDocument()
  })

  it("a pull request's Remove is drawn for an editor, not for a viewer", () => {
    const remove = { name: new RegExp(`^${REMOVE_PULL_REQUEST}$`) }
    host.state = as('editor')
    render(<TicketPullRequestSection pullRequest={PULL_REQUEST} taskId="1139" />)
    expect(screen.getByRole('button', remove)).toBeInTheDocument()
    cleanup()
    host.state = as('viewer')
    render(<TicketPullRequestSection pullRequest={PULL_REQUEST} taskId="1139" />)
    expect(screen.getByText('feat/x')).toBeInTheDocument()
    expect(screen.queryByRole('button', remove)).not.toBeInTheDocument()
  })
})
