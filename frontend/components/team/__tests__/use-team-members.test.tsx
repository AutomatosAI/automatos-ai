import { renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), patch: vi.fn() }))
const edition = vi.hoisted(() => ({ invitationsAvailable: true }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-edition', () => ({
  isRouteAvailableInEdition: (path: string) => (path === '/team/invitations' ? edition.invitationsAvailable : true),
}))
vi.mock('@/lib/theme-host/api', () => ({
  themeErrorMessage: (err: unknown) => String(err),
  useStepUp: <T,>(fn: T) => fn,
}))
vi.mock('@/hooks/use-workspace', () => ({
  useWorkspace: () => ({ workspaceId: 'ws-1' }),
}))

import { useTeamMembers } from '../use-team-members'

describe('useTeamMembers (#1825)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    api.request.mockResolvedValue([])
  })

  it('skips GET .../team/invitations when invitations are unavailable in the edition (Enterprise)', async () => {
    edition.invitationsAvailable = false
    const { result } = renderHook(() => useTeamMembers())
    await waitFor(() => expect(result.current.loadingMembers).toBe(false))
    expect(api.request).toHaveBeenCalledTimes(1)
    expect(api.request).toHaveBeenCalledWith('/api/workspaces/ws-1/team/members')
    expect(result.current.pendingInvites).toEqual([])
  })

  it('fetches both members and invitations when invitations are available in the edition', async () => {
    edition.invitationsAvailable = true
    const { result } = renderHook(() => useTeamMembers())
    await waitFor(() => expect(result.current.loadingMembers).toBe(false))
    expect(api.request).toHaveBeenCalledWith('/api/workspaces/ws-1/team/members')
    expect(api.request).toHaveBeenCalledWith('/api/workspaces/ws-1/team/invitations')
  })
})
