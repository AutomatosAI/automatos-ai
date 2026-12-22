/**
 * PRD-292 §4.7 (US-205) — Governance, Questions and the Watchlist speak in plain words.
 *
 * A grant names its ticket by number and title (or "Ticket 42"), never `board_task:42`; a decided click says what was
 * allowed, never "Grant 12 granted"; a question never shows `board_task:<n>`; a watch reads Mission and Not scored and
 * its events read as words; the audit log names who acted and on what in words; the Policy pane never says F014 and
 * its budget windows read Per day, Per month and All time.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import type { ApprovalGrant, AuditLogRow, WatchEventRow, WatchRow } from '@/lib/api-client'

const stable = vi.hoisted(() => ({
  policy: { posture: 'balanced', agents_inherit_admin: false, route_overrides: {} },
  budget: {},
  status: { data: { policy_plane: { enforcing: true } } },
  audit: { rows: [] as AuditLogRow[], total: 0, limit: 25, offset: 0 },
  events: [] as WatchEventRow[],
}))

vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }), useSearchParams: () => new URLSearchParams() }))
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
  useWatchDetail: () => ({ data: { recent_events: stable.events }, isLoading: false }),
  useCancelWatch: () => ({ isLoading: false, mutateAsync: vi.fn() }),
}))
// Reference-stable data: PolicyPane seeds its state from these in effects (see governance-policy-pane.test.tsx).
vi.mock('@/components/command-center/governance/audit-state', () => ({ AuditStateLine: () => null }))
vi.mock('@/hooks/use-governance', () => ({
  usePolicy: () => ({ data: stable.policy }),
  useBudget: () => ({ data: stable.budget }),
  useGovernanceStatus: () => stable.status,
  useUpdatePolicy: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useUpdateBudget: () => ({ isLoading: false, mutateAsync: vi.fn() }),
  useGovernanceAuditLog: () => ({ data: stable.audit, isLoading: false, isError: false, error: null }),
  useAuditWho: () => ({ data: undefined }),
}))
const WATCH: WatchRow = vi.hoisted(() => ({
  id: 'w-1', title: 'Watch: Draft the Q4 memo', watch_type: 'scheduled_playbook', target_type: 'mission', target_id: 'run-42',
  status: 'watching', policy: 'run_and_report', success_criteria: null, quality_threshold: 0.8, final_score: null,
  final_score_display: 'unscored', final_verdict: null, actions_taken: 0, action_budget: 2, last_checked_at: null,
  next_check_at: null, deadline_at: null, created_at: null, closed_at: null,
}) as unknown as WatchRow)

import { GrantCard } from '../governance/grant-card'
import { approvalLead, decisionFailedLine, decisionLine, grantSubject } from '../governance/grant-words'
import { QuestionCard } from '../question-card'
import { NOT_SCORED, WatchlistTab, watchTypeWord } from '../watchlist-tab'
import { AuditPane } from '../governance/audit-pane'
import { PolicyPane } from '../governance/policy-pane'

function grant(overrides: Partial<ApprovalGrant> = {}): ApprovalGrant {
  return {
    id: 2827, workspace_id: 'ws', subject_type: 'board_task', subject_id: '42', tool_name: 'platform_update_task_status',
    risk_tier: null, agent_id: 9, status: 'pending', reason: null, estimated_cost_usd: null,
    requested_at: '2026-12-04T10:00:00Z', expires_at: null, granted_at: null, granted_by: null, revoked_at: null,
    revoked_by: null, ...overrides,
  }
}

const NAMED = { ticket: { id: 42, number: '#0042', title: 'Cafe questions' } }

function auditRow(overrides: Partial<AuditLogRow> = {}): AuditLogRow {
  return {
    id: 1, created_at: '2026-12-04T10:00:00Z', actor_type: 'agent', user_id: null, action: 'approval_grant:granted',
    resource_type: 'board_task', resource_id: '42', resource_name: null, details: {}, ...overrides,
  }
}

afterEach(() => {
  cleanup()
  stable.audit = { rows: [], total: 0, limit: 25, offset: 0 }
  stable.events = []
})

describe('a grant in words', () => {
  it('names what it allows without the platform prefix or underscores', () => {
    expect(approvalLead(grant())).toBe('Update a ticket')
    expect(approvalLead(grant({ tool_name: 'composio_GMAIL_SEND' }))).toBe('Gmail: send')
    expect(approvalLead(grant({ tool_name: null, kind: 'question', subject_type: 'tool_call' }))).toBe('A question')
    // PRD-315 7.1: an approval of a ticket was titled "An action".
    expect(approvalLead(grant({ tool_name: null, owner: NAMED }))).toBe('#0042 Cafe questions')
    expect(approvalLead(grant({ tool_name: null }))).toBe('Ticket 42')
  })

  it('names its ticket by number and title, else "Ticket <id>", never subject_type:id', () => {
    expect(grantSubject(grant({ owner: NAMED }))).toBe('Ticket #0042 · Cafe questions')
    expect(grantSubject(grant())).toBe('Ticket 42')
    expect(grantSubject(grant({ subject_type: 'playbook_run', subject_id: '7' }))).toBe('A Playbook run')
    expect(grantSubject(grant({ subject_type: 'tool_call', subject_id: 'a1b2c3' }))).toBeNull()
  })

  it('a decided click says what was approved, never "Grant 2827 granted"', () => {
    expect(decisionLine(grant({ owner: NAMED }), 'granted')).toBe('Approved: Update a ticket (#0042 Cafe questions)')
    expect(decisionLine(grant(), 'denied')).toBe('Rejected: Update a ticket (Ticket 42)')
    expect(decisionLine(grant({ tool_name: null, owner: NAMED }), 'granted')).toBe('Approved: #0042 Cafe questions')
    expect(decisionLine(grant({ subject_type: 'tool_call' }), 'revoked')).toBe('No longer approved: Update a ticket')
    expect(decisionFailedLine(grant(), 'granted')).toBe('Could not approve: Update a ticket')
  })

  it('the card shows the action and the ticket, never board_task:42', () => {
    render(<GrantCard grant={grant()} />)
    expect(screen.getByText('Update a ticket')).toBeInTheDocument()
    expect(screen.getByText('Ticket 42')).toBeInTheDocument()
    expect(screen.queryByText(/board_task/)).not.toBeInTheDocument()
    expect(screen.queryByText(/platform_update_task_status/)).not.toBeInTheDocument()
  })
})

describe('a question in words', () => {
  it('names its ticket, never board_task:<n>', () => {
    render(<QuestionCard q={grant({ id: 7, kind: 'question', tool_name: null, question_md: 'Ship A or B?', options: ['A', 'B'] })} />)
    expect(screen.getByText('Ticket 42')).toBeInTheDocument()
    expect(screen.queryByText(/board_task/)).not.toBeInTheDocument()
  })
})

describe('a watch in words', () => {
  it('reads what it watches and that it has no score yet', () => {
    expect(watchTypeWord('mission')).toBe('Mission')
    expect(watchTypeWord('playbook_execution')).toBe('Playbook run')
    expect(watchTypeWord('some_new_type')).toBe('some new type')
    render(<WatchlistTab />)
    expect(screen.getByText('Playbook')).toBeInTheDocument()
    expect(screen.getByText(NOT_SCORED)).toBeInTheDocument()
    expect(screen.queryByText('scheduled_playbook')).not.toBeInTheDocument()
    expect(screen.queryByText('unscored')).not.toBeInTheDocument()
  })

  it('its events read as words, without underscores', () => {
    const event = (event_type: string): WatchEventRow =>
      ({ event_type, summary: null, score: null, action_taken: null, requires_attention: false, created_at: null })
    stable.events = [event('created'), event('terminal'), event('budget_exhausted'), event('target_missing'), event('diagnosed')]
    render(<WatchlistTab />)
    fireEvent.click(screen.getByRole('button', { name: 'Show events' }))
    const timeline = screen.getByRole('list', { name: 'Watch events' })
    for (const word of ['started watching', 'finished', 'out of tries', 'work not found', 'diagnosed']) {
      expect(within(timeline).getByText(word)).toBeInTheDocument()
    }
    expect(within(timeline).queryByText(/_/)).not.toBeInTheDocument()
  })
})

describe('the audit log in words', () => {
  it('names who acted and what was acted on, never board_task:42', () => {
    stable.audit = { rows: [auditRow(), auditRow({ id: 2, actor_type: 'user', resource_type: 'agent', resource_name: 'Scout' })], total: 2, limit: 25, offset: 0 }
    render(<AuditPane />)
    const rows = screen.getAllByRole('row').slice(1)
    expect(within(rows[0]).getByText('Agent')).toBeInTheDocument()
    expect(within(rows[0]).getByText('Board task 42')).toBeInTheDocument()
    expect(within(rows[1]).getByText('User')).toBeInTheDocument()
    expect(within(rows[1]).getByText('Scout')).toBeInTheDocument()
    expect(screen.queryByText(/board_task:42/)).not.toBeInTheDocument()
  })
})

describe('the Policy pane in words', () => {
  it('explains the inherit switch without its feature code', () => {
    render(<PolicyPane />)
    expect(screen.queryByText(/F014/)).not.toBeInTheDocument()
    expect(screen.getByText(/only when the person it works for is an admin/)).toBeInTheDocument()
  })

  it('reads the budget windows as Per day, Per month and All time, sending the API values', () => {
    render(<PolicyPane />)
    for (const [value, label] of [['day', 'Per day'], ['month', 'Per month'], ['all', 'All time']]) {
      expect((screen.getByRole('option', { name: label }) as HTMLOptionElement).value).toBe(value)
    }
  })
})
