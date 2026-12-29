/**
 * PRD-315 8.5: removing a member and revoking an invitation ask in the page, by name, and send nothing before the
 * answer. A refusal is said and keeps the question open. A role change that is refused is said in a toast.
 */
import type { ReactNode } from 'react'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), patch: vi.fn() }))
const toastError = vi.hoisted(() => vi.fn())

vi.mock('sonner', () => ({ toast: { error: toastError } }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ orgId: null }) }))
vi.mock('@/lib/theme-host/api', () => ({ themeErrorMessage: (error: Error) => error.message, useStepUp: <T,>(fn: T) => fn }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false, error: null }) }))
vi.mock('@/components/shared', () => ({
  PageHeader: ({ title, actions }: { title: string; actions?: ReactNode }) => <header><h1>{title}</h1>{actions}</header>,
  SearchInput: () => null,
}))

import { TeamManagement } from '../team-management'

const MEMBER = {
  id: 5, user_id: '9', email: 'sam@example.test', name: 'Sam Example', role: 'editor', joined_at: '2026-10-01T00:00:00Z',
  last_active_at: null, tool_runs_30d: null, chats_30d: null, invited_by_email: null,
}
const INVITATION = {
  id: 41, email: 'new@example.test', role: 'viewer', status: 'pending', expires_at: '2026-12-31T00:00:00Z', created_at: '2026-12-01T00:00:00Z',
}
const REMOVE = '/api/workspaces/ws-1/team/members/5'
const REVOKE = '/api/workspaces/ws-1/team/invitations/41'
const DELETE = { method: 'DELETE' }

/** The reads answer the member and the invitation; a delete answers `onDelete`. */
function server(onDelete: () => Promise<unknown>) {
  api.request.mockImplementation((path: string, options?: { method?: string }) => {
    if (options?.method === 'DELETE') return onDelete()
    return Promise.resolve(path.endsWith('/members') ? [MEMBER] : [INVITATION])
  })
}

const question = () => screen.findByRole('alertdialog')
const answer = async (name: string) => fireEvent.click(within(await question()).getByRole('button', { name }))

beforeEach(() => {
  api.request.mockReset()
  api.patch.mockReset()
  toastError.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.spyOn(console, 'warn').mockImplementation(() => {})
})

describe('removing a member', () => {
  it('asks by name and email, and sends the removal once it is answered', async () => {
    server(() => Promise.resolve({ status: 'success' }))
    render(<TeamManagement />)
    fireEvent.click(await screen.findByRole('button', { name: 'Remove member' }))

    expect(await question()).toHaveTextContent('Remove Sam Example from this workspace?')
    expect(await question()).toHaveTextContent('sam@example.test loses access to this workspace at once.')
    expect(api.request).not.toHaveBeenCalledWith(REMOVE, DELETE)

    await answer('Remove')
    await waitFor(() => expect(api.request).toHaveBeenCalledWith(REMOVE, DELETE))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(toastError).not.toHaveBeenCalled()
  })

  it('sends nothing when it is cancelled', async () => {
    server(() => Promise.resolve({ status: 'success' }))
    render(<TeamManagement />)
    fireEvent.click(await screen.findByRole('button', { name: 'Remove member' }))
    await answer('Cancel')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(api.request).not.toHaveBeenCalledWith(REMOVE, DELETE)
  })

  it('says the reason when it is refused, and keeps the question open', async () => {
    server(() => Promise.reject(new Error('The owner cannot be removed.')))
    render(<TeamManagement />)
    fireEvent.click(await screen.findByRole('button', { name: 'Remove member' }))
    await answer('Remove')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('The member was not removed', { description: 'The owner cannot be removed.' }))
    expect(await question()).toBeInTheDocument()

    await answer('Cancel')
    expect(await screen.findByRole('alert')).toHaveTextContent('The owner cannot be removed.')
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss alert' }))
    expect(screen.queryByRole('alert')).toBeNull()
  })
})

describe('revoking an invitation', () => {
  it('asks with the invited email, and sends it once it is answered', async () => {
    server(() => Promise.resolve({ status: 'success' }))
    render(<TeamManagement />)
    fireEvent.click(await screen.findByRole('button', { name: 'Revoke' }))
    expect(await question()).toHaveTextContent('Revoke the invitation to new@example.test?')
    expect(api.request).not.toHaveBeenCalledWith(REVOKE, DELETE)

    await answer('Revoke')
    await waitFor(() => expect(api.request).toHaveBeenCalledWith(REVOKE, DELETE))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  })

  it('says the reason when it is refused, and keeps the question open', async () => {
    server(() => Promise.reject(new Error('Invitation already accepted')))
    render(<TeamManagement />)
    fireEvent.click(await screen.findByRole('button', { name: 'Revoke' }))
    await answer('Revoke')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('The invitation was not revoked', { description: 'Invitation already accepted' }))
    expect(await question()).toBeInTheDocument()

    await answer('Cancel')
    expect(await screen.findByRole('alert')).toHaveTextContent('Invitation already accepted')
  })
})

describe('changing a role', () => {
  it('says the reason in a toast and a dismissible inline banner when it is refused', async () => {
    server(() => Promise.resolve({}))
    api.patch.mockRejectedValue(new Error('Only an owner can do this.'))
    render(<TeamManagement />)
    fireEvent.change(await screen.findByDisplayValue('Editor'), { target: { value: 'admin' } })
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Only an owner can do this.'))
    expect(await screen.findByRole('alert')).toHaveTextContent('Only an owner can do this.')

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss alert' }))
    expect(screen.queryByRole('alert')).toBeNull()
  })
})
