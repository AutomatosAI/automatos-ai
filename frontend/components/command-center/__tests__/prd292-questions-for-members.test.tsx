/**
 * PRD-292 (owner's decision, 4 Dec 2026): questions are read by every workspace role and answered by
 * members too; approvals unchanged.
 *
 * On the web: a workspace member's Questions tab lists the open question with its options, answer box
 * and Dismiss, and both an answer (POST /answer) and Dismiss (POST /deny, the question's dismiss) reach
 * the API. A viewer's lists the same question and draws no control, so nothing is posted. The menu and
 * the section row read the open questions for both (counts.test.ts, command-center-shell-questions).
 *
 * The real apiClient and hooks run over a stubbed fetch, so every call travels the real path.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ApprovalGrant } from '@/lib/api-client'

type Role = 'member' | 'viewer'

const host = vi.hoisted(() => ({ role: 'member' as Role }))

vi.mock('@/components/workspace-provider', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/components/workspace-provider')>()),
  // As components/workspace-provider.tsx builds it: canEdit is false for a viewer only.
  useWorkspaceOptional: () => ({ workspace: { role: host.role }, isLoading: false, canEdit: host.role !== 'viewer' }),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: unknown; children: ReactNode }) => (
    <a href={String(href)} {...rest}>
      {children}
    </a>
  ),
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }))

import { QuestionsTab } from '../questions-tab'

const LIST = 'GET /api/v1/approval-grants'
const ANSWER = 'POST /api/v1/approval-grants/7/answer'
const DISMISS = 'POST /api/v1/approval-grants/7/deny'

const QUESTION: ApprovalGrant = {
  id: 7, workspace_id: 'ws', subject_type: 'board_task', subject_id: '42', tool_name: null, risk_tier: null,
  agent_id: 9, status: 'pending', reason: null, estimated_cost_usd: null, requested_at: '2026-12-04T10:00:00Z',
  expires_at: null, granted_at: null, granted_by: null, revoked_at: null, revoked_by: null,
  kind: 'question', question_md: 'Ship **A** or **B**?', options: ['A', 'B'], asked_by_agent_id: 9,
}

/** The API over a stubbed fetch: the list answers with the question, every other call 200 {}; calls are kept. */
function stubApi(): string[] {
  const calls: string[] = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    const route = `${init.method ?? 'GET'} ${new URL(String(url), 'http://app.test').pathname}`
    calls.push(route)
    const body = route === LIST ? { grants: [QUESTION] } : {}
    return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
  }))
  return calls
}

function renderTab(role: Role): string[] {
  host.role = role
  const calls = stubApi()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(<QueryClientProvider client={client}><QuestionsTab /></QueryClientProvider>)
  return calls
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  host.role = 'member'
})

describe('PRD-292 — a workspace member answers questions', () => {
  it('lists the question with its options, answer box and Dismiss, and an option answers it', async () => {
    const calls = renderTab('member')

    expect(await screen.findByLabelText('Question')).toHaveTextContent('Ship A or B?')
    expect(screen.getByRole('group', { name: 'Answer options' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Dismiss/ })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'B' }))
    await waitFor(() => expect(calls).toContain(ANSWER))
  })

  it('dismisses a question (the deny route, the question\'s dismiss)', async () => {
    const calls = renderTab('member')

    await screen.findByLabelText('Question')
    fireEvent.click(screen.getByRole('button', { name: /Dismiss/ }))
    await waitFor(() => expect(calls).toContain(DISMISS))
  })
})

describe('PRD-292 — a workspace viewer reads questions only', () => {
  it('lists the same question and draws no control, so nothing is posted', async () => {
    const calls = renderTab('viewer')

    expect(await screen.findByLabelText('Question')).toHaveTextContent('Ship A or B?')
    expect(screen.queryByRole('group', { name: 'Answer options' })).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Answer' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Dismiss|Answer/ })).not.toBeInTheDocument()
    expect(calls.filter((call) => call.startsWith('POST'))).toEqual([])
    expect(calls).toContain(LIST)
  })
})
