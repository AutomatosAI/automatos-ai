/**
 * PRD-315 3.6: when the members do not load, the Team page says so and offers Try again. It showed
 * "0 Members" and "No members found using that search."
 */
import type { ReactNode } from 'react'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), patch: vi.fn() }))
const workspace = vi.hoisted(() => ({ value: { workspaceId: 'ws-1' as string | null, loading: false, error: null as string | null } }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ orgId: null }) }))
vi.mock('@/lib/theme-host/api', () => ({ themeErrorMessage: String, useStepUp: <T,>(fn: T) => fn }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => workspace.value }))
vi.mock('@/components/shared', async () => ({
  PageHeader: ({ title, actions }: { title: string; actions?: ReactNode }) => <header><h1>{title}</h1>{actions}</header>,
  SearchInput: (await import('@/components/shared/search-input')).SearchInput,
}))

import { TeamManagement } from '../team-management'

const MEMBER = {
  id: 5, user_id: '9', email: 'sam@example.test', name: 'Sam', role: 'editor', joined_at: '2026-10-01T00:00:00Z',
  last_active_at: null, tool_runs_30d: null, chats_30d: null, invited_by_email: null,
}
const NONE_FOUND = 'No members found using that search.'

/** The members' read answers `answer`; the invitations' read answers none. */
function membersAnswer(answer: () => Promise<unknown>) {
  api.request.mockImplementation((path: string) => (path.endsWith('/members') ? answer() : Promise.resolve([])))
}

beforeEach(() => {
  vi.restoreAllMocks()
  api.request.mockReset()
  workspace.value = { workspaceId: 'ws-1', loading: false, error: null }
  vi.spyOn(console, 'error').mockImplementation(() => {})
})

describe('the Team page when its members do not load', () => {
  it('says so, counts nobody, and shows them once a retry works', async () => {
    membersAnswer(() => Promise.reject(new Error('500')))
    render(<TeamManagement />)

    expect(await screen.findByRole('alert')).toHaveTextContent('The members did not load')
    expect(screen.queryByText(NONE_FOUND)).toBeNull()
    expect(screen.queryByText(/\d+ Members/)).toBeNull()

    membersAnswer(() => Promise.resolve([MEMBER]))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

    expect(await screen.findByText('sam@example.test')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByText(/1 Members/)).toBeInTheDocument()
  })

  it('says so when the workspace itself was not read and disables Invite Member', async () => {
    workspace.value = { workspaceId: null, loading: false, error: 'Failed to load workspace configuration' }
    render(<TeamManagement />)

    expect(await screen.findByRole('alert')).toHaveTextContent('The members did not load')
    expect(screen.queryByText(NONE_FOUND)).toBeNull()
    expect(api.request).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Invite Member' })).toBeDisabled()
  })

  it('disables Invite Member while the workspace is still loading', () => {
    workspace.value = { workspaceId: null, loading: true, error: null }
    render(<TeamManagement />)

    expect(screen.getByRole('button', { name: 'Invite Member' })).toBeDisabled()
  })

  it('still says a search found nobody when the members are there', async () => {
    membersAnswer(() => Promise.resolve([MEMBER]))
    render(<TeamManagement />)
    await screen.findByText('sam@example.test')

    fireEvent.change(screen.getByPlaceholderText('Search members by name or email...'), { target: { value: 'nobody' } })

    await waitFor(() => expect(screen.getByText(NONE_FOUND)).toBeInTheDocument())
    expect(screen.queryByRole('alert')).toBeNull()
  })
})
