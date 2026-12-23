import React from 'react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'

const {
  useAuthMock,
  useClerkSignOutMock,
  useUserMock,
  useOrganizationMock,
  routerPushMock,
  apiRequestMock,
} = vi.hoisted(() => ({
  useAuthMock: vi.fn(),
  useClerkSignOutMock: vi.fn(),
  useUserMock: vi.fn(),
  useOrganizationMock: vi.fn(),
  routerPushMock: vi.fn(),
  apiRequestMock: vi.fn(),
}))

vi.mock('@clerk/nextjs', () => ({
  useAuth: () => useAuthMock(),
  useUser: () => useUserMock(),
  useSession: () => ({ isLoaded: true, session: null }),
  useClerk: () => ({ signOut: useClerkSignOutMock }),
  useOrganization: () => useOrganizationMock(),
  SignIn: () => <div data-testid="clerk-sign-in" />,
  SignUp: () => <div data-testid="clerk-sign-up" />,
}))
vi.mock('next/navigation', () => ({
  usePathname: () => '/chat',
  useRouter: () => ({ push: routerPushMock }),
  useSearchParams: () => new URLSearchParams('token=tok_123'),
}))
vi.mock('@/lib/auth-edition', () => ({
  isSaaS: true,
  isEnterprise: false,
  isLocal: false,
  isLocalEdition: () => false,
  isRouteAvailableInEdition: () => true,
}))
vi.mock('@/lib/api-client', () => ({
  apiClient: { request: apiRequestMock },
}))

import { WorkspaceProvider, useWorkspace } from '@/components/workspace-provider'
import AcceptInvitationPage from '@/app/accept-invitation/page'

function SwitchHarness({ onLoadingObserved }: { readonly onLoadingObserved: (loading: boolean, wsId: string | undefined) => void }) {
  const { workspace, isLoading, switchWorkspace, error } = useWorkspace()
  onLoadingObserved(isLoading, workspace?.id)
  const { data } = useQuery({
    queryKey: ['billing', 'summary'],
    queryFn: async () => `summary:${localStorage.getItem('last_active_workspace')}`,
  })
  const { data: menuData } = useQuery({
    queryKey: ['menu', workspace?.id ?? 'none'],
    enabled: Boolean(workspace?.id),
    queryFn: async () => `menu:${workspace?.id}:${localStorage.getItem('last_active_workspace')}`,
  })
  return (
    <div>
      <span data-testid="active-ws">{workspace?.id ?? 'none'}</span>
      <span data-testid="ws-error">{error ? error.message : 'ok'}</span>
      <span data-testid="mounted-query">{data ?? 'loading'}</span>
      <span data-testid="ws-keyed-query">{menuData ?? 'loading'}</span>
      <button type="button" onClick={() => void switchWorkspace?.('ws-2')}>
        switch-2
      </button>
      <button type="button" onClick={() => void switchWorkspace?.('ws-revoked')}>
        switch-revoked
      </button>
    </div>
  )
}

describe('PRD-304 Wave 1 — WorkspaceProvider.switchWorkspace & AcceptInvitationPage account switch', () => {
  beforeEach(() => {
    useAuthMock.mockReset()
    useClerkSignOutMock.mockReset()
    useUserMock.mockReset()
    useOrganizationMock.mockReset()
    routerPushMock.mockReset()
    apiRequestMock.mockReset()
    localStorage.clear()
  })
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('switchWorkspace updates localStorage before resetting mounted queries and refuses silent fallback', async () => {
    useAuthMock.mockReturnValue({ isSignedIn: true, getToken: vi.fn().mockResolvedValue('jwt') })
    useOrganizationMock.mockReturnValue({ organization: null })

    vi.spyOn(global, 'fetch').mockImplementation(async (_input, init) => {
      const headers = (init?.headers ?? {}) as Record<string, string>
      const requested = headers['X-Workspace-ID']
      if (requested === 'ws-2') {
        return new Response(JSON.stringify({ id: 'ws-2', name: 'Team', slug: 'team', role: 'admin' }), { status: 200 })
      }
      // Simulates hybrid.py falling back to personal ws-1 for a revoked workspace ID.
      return new Response(JSON.stringify({ id: 'ws-1', name: 'Personal', slug: 'personal', role: 'owner' }), { status: 200 })
    })

    localStorage.setItem('last_active_workspace', 'ws-1')
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    let sawLoadingWhilePopulated = false
    render(
      <QueryClientProvider client={client}>
        <WorkspaceProvider>
          <SwitchHarness
            onLoadingObserved={(loading, wsId) => {
              if (loading && wsId) sawLoadingWhilePopulated = true
            }}
          />
        </WorkspaceProvider>
      </QueryClientProvider>,
    )

    await waitFor(() => {
      expect(screen.getByTestId('active-ws')).toHaveTextContent('ws-1')
      expect(screen.getByTestId('mounted-query')).toHaveTextContent('summary:ws-1')
      expect(screen.getByTestId('ws-keyed-query')).toHaveTextContent('menu:ws-1:ws-1')
    })

    fireEvent.click(screen.getByText('switch-2'))
    await waitFor(() => {
      expect(screen.getByTestId('active-ws')).toHaveTextContent('ws-2')
      expect(screen.getByTestId('mounted-query')).toHaveTextContent('summary:ws-2')
      expect(screen.getByTestId('ws-keyed-query')).toHaveTextContent('menu:ws-2:ws-2')
    })
    // Workspace-keyed oldId cache must be removed (not poisoned with ws-2 data) and isLoading must stay false.
    expect(client.getQueryData(['menu', 'ws-1'])).toBeUndefined()
    expect(sawLoadingWhilePopulated).toBe(false)

    // Revoked workspace where backend silently returns ws-1 MUST NOT overwrite ws-2 or set global error.
    fireEvent.click(screen.getByText('switch-revoked'))
    await waitFor(() => {
      expect(screen.getByTestId('active-ws')).toHaveTextContent('ws-2')
      expect(screen.getByTestId('ws-error')).toHaveTextContent('ok')
      expect(localStorage.getItem('last_active_workspace')).toBe('ws-2')
    })
  })

  it('AcceptInvitationPage clears acceptError on Clerk SPA sign-out so re-sign-in accepts cleanly', async () => {
    const signOutMock = useClerkSignOutMock.mockResolvedValue(undefined)
    let authState = { isLoaded: true, isSignedIn: true, signOut: signOutMock }
    let userEmail = 'wrong@example.com'

    useAuthMock.mockImplementation(() => authState)
    useUserMock.mockImplementation(() => ({
      user: { primaryEmailAddress: { emailAddress: userEmail } },
    }))

    vi.spyOn(global, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({
          email: 'invited@example.com',
          role: 'editor',
          workspace_name: 'Acme',
          inviter_name: 'Alice',
          expires_at: '2099-01-01T00:00:00Z',
          expired: false,
          accepted: false,
        }),
        { status: 200 },
      ),
    )

    apiRequestMock
      .mockRejectedValueOnce(new Error('Invitation email mismatch'))
      .mockResolvedValueOnce({ workspace_id: 'ws-acme', workspace_name: 'Acme', role: 'editor', already_member: false })

    localStorage.setItem('last_active_workspace', 'ws-account-a')
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const wrap = (ui: React.ReactElement) => <QueryClientProvider client={client}>{ui}</QueryClientProvider>
    const { rerender } = render(wrap(<AcceptInvitationPage />))
    const signOutBtn = await screen.findByTestId('accept-invite-sign-out')
    fireEvent.click(signOutBtn)
    await waitFor(() => {
      expect(signOutMock).toHaveBeenCalledWith({ redirectUrl: '/accept-invitation?token=tok_123' })
      expect(localStorage.getItem('last_active_workspace')).toBeNull()
    })

    // Clerk SPA signOut transitions isSignedIn -> false, clearing acceptError.
    authState = { isLoaded: true, isSignedIn: false, signOut: signOutMock }
    rerender(wrap(<AcceptInvitationPage />))
    expect(await screen.findByTestId('clerk-sign-up')).toBeInTheDocument()

    // Signing back in with the invited address must immediately re-run POST /api/team/accept-invitation.
    userEmail = 'invited@example.com'
    authState = { isLoaded: true, isSignedIn: true, signOut: signOutMock }
    rerender(wrap(<AcceptInvitationPage />))
    expect(await screen.findByText("You're in!")).toBeInTheDocument()
    expect(apiRequestMock).toHaveBeenCalledTimes(2)
  })
})
