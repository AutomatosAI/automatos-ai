import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), patch: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/theme-host/api', () => ({
  themeErrorMessage: (err: unknown) => String(err),
  useStepUp: <T,>(fn: T) => fn,
}))
vi.mock('@/hooks/use-workspace', () => ({
  useWorkspace: () => ({ workspaceId: 'ws-1' }),
}))

describe('useTeamMembers (#1825 — real auth-edition rule)', () => {
  const originalEdition = process.env.NEXT_PUBLIC_AUTH_EDITION

  beforeEach(() => {
    vi.resetModules()
    vi.clearAllMocks()
    api.request.mockResolvedValue([])
  })

  afterEach(() => {
    if (originalEdition === undefined) {
      delete process.env.NEXT_PUBLIC_AUTH_EDITION
    } else {
      process.env.NEXT_PUBLIC_AUTH_EDITION = originalEdition
    }
  })

  it('skips GET .../team/invitations under NEXT_PUBLIC_AUTH_EDITION=enterprise', async () => {
    process.env.NEXT_PUBLIC_AUTH_EDITION = 'enterprise'
    const { useTeamMembers } = await import('../use-team-members')
    const { result } = renderHook(() => useTeamMembers())
    await waitFor(() => expect(result.current.loadingMembers).toBe(false))
    expect(api.request).toHaveBeenCalledTimes(1)
    expect(api.request).toHaveBeenCalledWith('/api/workspaces/ws-1/team/members')
    expect(result.current.pendingInvites).toEqual([])
  })

  it('fetches both members and invitations under NEXT_PUBLIC_AUTH_EDITION=saas', async () => {
    process.env.NEXT_PUBLIC_AUTH_EDITION = 'saas'
    const { useTeamMembers } = await import('../use-team-members')
    const { result } = renderHook(() => useTeamMembers())
    await waitFor(() => expect(result.current.loadingMembers).toBe(false))
    expect(api.request).toHaveBeenCalledWith('/api/workspaces/ws-1/team/members')
    expect(api.request).toHaveBeenCalledWith('/api/workspaces/ws-1/team/invitations')
  })
})
