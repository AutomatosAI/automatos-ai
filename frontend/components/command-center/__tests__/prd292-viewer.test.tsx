/**
 * PRD-292 §4.10 (US-208, D11) — a viewer's Command Center is read-only.
 *
 * useCanAct reads the workspace's own `canEdit` (PRD-195, the agent page's rule): false for a viewer and while the
 * workspace loads, true for every other role and outside the provider. ViewerNotice says "You have read-only access."
 * to a viewer only. A viewer's Watchlist, Questions and Governance cards draw no Cancel, answer box or grant buttons;
 * an editor's do. Governance's admin panes tell a non-admin who they are for.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, renderHook, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import type { ApprovalGrant, WatchRow } from '@/lib/api-client'

type Role = 'owner' | 'admin' | 'editor' | 'member' | 'viewer'
type WorkspaceState = { workspace: { role: Role } | null; isLoading: boolean; canEdit: boolean } | null

const host = vi.hoisted(() => ({ state: null as WorkspaceState }))

vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => host.state }))
vi.mock('@/lib/auth-edition', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/auth-edition')>()),
  isLocal: false,
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: unknown; children: ReactNode }) => <a href={String(href)} {...rest}>{children}</a>,
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }))
vi.mock('@/hooks/use-approval-grants', () => ({
  useApprovalGrants: () => ({ data: { grants: [] }, isLoading: false, isError: false }),
  useGrantApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useDenyApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useRevokeApproval: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useAnswerQuestion: () => ({ isLoading: false, mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-missions-api', () => ({
  useMissions: () => ({ data: { missions: [] } }),
  useApproveMission: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useRejectMission: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useUpdateMissionPlan: () => ({ isLoading: false, mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-watches-api', () => ({
  useWatches: () => ({ data: { watches: [WATCH], total: 1 }, isLoading: false, isError: false }),
  useWatchDetail: () => ({ data: undefined, isLoading: false }),
  useCancelWatch: () => ({ isLoading: false, mutateAsync: vi.fn() }),
}))
const WATCH: WatchRow = vi.hoisted(() => ({
  id: 'w-1', title: 'Watch: Draft the Q4 memo', watch_type: 'mission', target_type: 'mission', target_id: 'run-42',
  status: 'watching', policy: 'run_and_report', success_criteria: null, quality_threshold: 0.8, final_score: null,
  final_score_display: 'unscored', final_verdict: null, actions_taken: 0, action_budget: 2, last_checked_at: null,
  next_check_at: null, deadline_at: null, created_at: null, closed_at: null,
}) as unknown as WatchRow)

import { useCanAct } from '../use-can-act'
import { ViewerNotice } from '../viewer-notice'
import { WatchlistTab } from '../watchlist-tab'
import { QuestionCard } from '../question-card'
import { GrantCard } from '../governance/grant-card'
import { AdminOnly, adminOnlyLine } from '../governance/admin-only'

/** The workspace provider's value for a role, as components/workspace-provider.tsx builds it. */
function as(role: Role): WorkspaceState {
  return { workspace: { role }, isLoading: false, canEdit: role !== 'viewer' }
}

function grant(overrides: Partial<ApprovalGrant> = {}): ApprovalGrant {
  return {
    id: 8, workspace_id: 'ws', subject_type: 'board_task', subject_id: '42', tool_name: 'composio_gmail_send',
    risk_tier: null, agent_id: 9, status: 'pending', reason: null, estimated_cost_usd: null,
    requested_at: '2026-12-04T10:00:00Z', expires_at: null, granted_at: null, granted_by: null, revoked_at: null,
    revoked_by: null, ...overrides,
  }
}

const QUESTION = grant({ id: 7, kind: 'question', tool_name: null, question_md: 'Ship A or B?', options: ['A', 'B'] })

afterEach(() => {
  cleanup()
  host.state = null
})

describe('useCanAct — the workspace role, read once', () => {
  it.each([
    ['owner', true], ['admin', true], ['editor', true], ['member', true], ['viewer', false],
  ] as const)('a workspace %s → %s', (role, expected) => {
    host.state = as(role)
    expect(renderHook(() => useCanAct()).result.current).toBe(expected)
  })

  it('is false while the workspace loads (no control flashes for a viewer)', () => {
    host.state = { workspace: null, isLoading: true, canEdit: true }
    expect(renderHook(() => useCanAct()).result.current).toBe(false)
  })

  it('is true outside the workspace provider, as the theme SDK useRole answers there', () => {
    host.state = null
    expect(renderHook(() => useCanAct()).result.current).toBe(true)
  })
})

describe('ViewerNotice — the agent page\'s line, for a viewer only', () => {
  it('a viewer reads "You have read-only access."', () => {
    host.state = as('viewer')
    render(<ViewerNotice />)
    expect(screen.getByRole('status')).toHaveTextContent('You have read-only access.')
  })

  it.each(['owner', 'admin', 'editor', 'member'] as const)('a workspace %s reads nothing', (role) => {
    host.state = as(role)
    const { container } = render(<ViewerNotice />)
    expect(container).toBeEmptyDOMElement()
  })

  it('nothing while the workspace loads, nor outside the provider', () => {
    host.state = { workspace: null, isLoading: true, canEdit: true }
    expect(render(<ViewerNotice />).container).toBeEmptyDOMElement()
    cleanup()
    host.state = null
    expect(render(<ViewerNotice />).container).toBeEmptyDOMElement()
  })
})

describe('a viewer\'s cards draw no control that changes anything', () => {
  it('Watchlist: an editor can Cancel a live watch, a viewer cannot', () => {
    host.state = as('editor')
    render(<WatchlistTab />)
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeInTheDocument()
    cleanup()
    host.state = as('viewer')
    render(<WatchlistTab />)
    expect(screen.getByText('Watch: Draft the Q4 memo')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Cancel' })).not.toBeInTheDocument()
  })

  it('Questions: an editor gets the options, the answer box and Dismiss; a viewer reads the question only', () => {
    host.state = as('editor')
    render(<QuestionCard q={QUESTION} />)
    expect(screen.getByRole('button', { name: 'A' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Dismiss/ })).toBeInTheDocument()
    cleanup()
    host.state = as('viewer')
    render(<QuestionCard q={QUESTION} />)
    expect(screen.getByLabelText('Question')).toHaveTextContent('Ship A or B?')
    expect(screen.queryByRole('group', { name: 'Answer options' })).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Answer' })).not.toBeInTheDocument()
    expect(screen.queryByText('Answer in your own words instead')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Dismiss|Answer/ })).not.toBeInTheDocument()
  })

  it('Governance: an editor gets Approve and Reject (and Revoke on an approved one); a viewer only opens the details', () => {
    host.state = as('editor')
    render(<><GrantCard grant={grant()} /><GrantCard grant={grant({ id: 9, status: 'granted' })} /></>)
    for (const name of ['Approve', 'Reject', 'Revoke']) expect(screen.getByRole('button', { name })).toBeInTheDocument()
    cleanup()
    host.state = as('viewer')
    render(<><GrantCard grant={grant()} /><GrantCard grant={grant({ id: 9, status: 'granted' })} /></>)
    expect(screen.getAllByText('Gmail: send')).toHaveLength(2)
    expect(screen.getAllByRole('button').map((button) => button.textContent)).toEqual(['Details', 'Details'])
  })
})

describe('Governance\'s admin panes say who they are for', () => {
  it.each(['editor', 'member', 'viewer'] as const)('a workspace %s reads that the audit log is for workspace admins', (role) => {
    host.state = as(role)
    render(<AdminOnly what="The audit log"><div data-testid="pane-audit" /></AdminOnly>)
    expect(screen.getByText(adminOnlyLine('The audit log'))).toBeInTheDocument()
    expect(screen.getByText(/is for workspace admins/)).toBeInTheDocument()
    expect(screen.queryByTestId('pane-audit')).not.toBeInTheDocument()
  })

  it.each(['owner', 'admin'] as const)('a workspace %s gets the pane', (role) => {
    host.state = as(role)
    render(<AdminOnly what="The audit log"><div data-testid="pane-audit" /></AdminOnly>)
    expect(screen.getByTestId('pane-audit')).toBeInTheDocument()
    expect(screen.queryByText(/is for workspace admins/)).not.toBeInTheDocument()
  })

  it('waits while the workspace loads, and leaves the server to decide outside the provider', () => {
    host.state = { workspace: null, isLoading: true, canEdit: true }
    render(<AdminOnly what="Compliance"><div data-testid="pane-compliance" /></AdminOnly>)
    expect(screen.getByText('Loading…')).toBeInTheDocument()
    expect(screen.queryByTestId('pane-compliance')).not.toBeInTheDocument()
    cleanup()
    host.state = null
    render(<AdminOnly what="Compliance"><div data-testid="pane-compliance" /></AdminOnly>)
    expect(screen.getByTestId('pane-compliance')).toBeInTheDocument()
  })

  it('draws the pane when the workspace could not be read (no role to judge by: the server decides)', () => {
    host.state = { workspace: null, isLoading: false, canEdit: true }
    render(<AdminOnly what="The audit log"><div data-testid="pane-audit" /></AdminOnly>)
    expect(screen.getByTestId('pane-audit')).toBeInTheDocument()
  })

  it("keeps an admin's pane mounted while a known workspace is fetched again", () => {
    host.state = { workspace: { role: 'admin' }, isLoading: true, canEdit: true }
    render(<AdminOnly what="The audit log"><div data-testid="pane-audit" /></AdminOnly>)
    expect(screen.getByTestId('pane-audit')).toBeInTheDocument()
    expect(screen.queryByText('Loading…')).not.toBeInTheDocument()
  })
})
