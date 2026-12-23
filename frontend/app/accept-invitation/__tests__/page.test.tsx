import React from 'react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const {
    useAuthMock,
    useClerkSignOutMock,
    useUserMock,
    routerPushMock,
    apiRequestMock,
} = vi.hoisted(() => ({
    useAuthMock: vi.fn(),
    useClerkSignOutMock: vi.fn(),
    useUserMock: vi.fn(),
    routerPushMock: vi.fn(),
    apiRequestMock: vi.fn(),
}))

vi.mock('@clerk/nextjs', () => ({
    useAuth: () => useAuthMock(),
    useClerk: () => ({ signOut: useClerkSignOutMock }),
    useUser: () => useUserMock(),
    useSession: () => ({ isLoaded: true, isSignedIn: false, session: null }),
    useOrganization: () => ({ isLoaded: true, organization: null, membership: null }),
    SignIn: () => <div data-testid="clerk-sign-in" />,
    SignUp: () => <div data-testid="clerk-sign-up" />,
}))

vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: routerPushMock }),
    useSearchParams: () => new URLSearchParams('token=tok_abc'),
}))

vi.mock('@/lib/auth-edition', () => ({
    isSaaS: true,
    isEnterprise: false,
    isLocal: false,
    isRouteAvailableInEdition: () => true,
}))

vi.mock('@/lib/api-client', () => ({
    apiClient: { request: apiRequestMock },
}))

vi.mock('@/components/workspace-provider', () => ({
    resetNonQueryWorkspaceStores: vi.fn(),
}))

import AcceptInvitationPage from '../page'
import { useMissionStore } from '@/stores/mission-store'

const INVITE_INFO = {
    email: 'alex@acme.io',
    role: 'Editor',
    workspace_name: 'Acme Engineering',
    inviter_name: 'Alex Rivera',
    expires_at: '2099-01-01T00:00:00Z',
    expired: false,
    accepted: false,
}

function renderPage() {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    return render(
        <QueryClientProvider client={client}>
            <AcceptInvitationPage />
        </QueryClientProvider>,
    )
}

describe('AcceptInvitationPage hardening', () => {
    const originalWindowApiUrl = (window as Window & { __NEXT_PUBLIC_API_URL__?: string }).__NEXT_PUBLIC_API_URL__

    beforeEach(() => {
        useAuthMock.mockReset()
        useClerkSignOutMock.mockReset()
        useUserMock.mockReset()
        routerPushMock.mockReset()
        apiRequestMock.mockReset()
        window.localStorage.clear()
        useMissionStore.getState().setActivePlanningMissionId(null)
        vi.stubEnv('NEXT_PUBLIC_API_URL', '')
        delete (window as Window & { __NEXT_PUBLIC_API_URL__?: string }).__NEXT_PUBLIC_API_URL__
    })

    afterEach(() => {
        vi.useRealTimers()
        vi.restoreAllMocks()
        vi.unstubAllEnvs()
        if (originalWindowApiUrl !== undefined) {
            (window as Window & { __NEXT_PUBLIC_API_URL__?: string }).__NEXT_PUBLIC_API_URL__ = originalWindowApiUrl
        } else {
            delete (window as Window & { __NEXT_PUBLIC_API_URL__?: string }).__NEXT_PUBLIC_API_URL__
        }
    })

    it('fetches invitation metadata using apiBaseUrl() rather than raw NEXT_PUBLIC_API_URL', async () => {
        ;(window as Window & { __NEXT_PUBLIC_API_URL__?: string }).__NEXT_PUBLIC_API_URL__ = 'https://runtime-api.example.test'
        useAuthMock.mockReturnValue({ isLoaded: true, isSignedIn: false, signOut: vi.fn() })
        useUserMock.mockReturnValue({ user: null })

        const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValue(
            new Response(JSON.stringify(INVITE_INFO), { status: 200 }),
        )

        renderPage()

        await waitFor(() => {
            expect(fetchSpy).toHaveBeenCalledWith(
                'https://runtime-api.example.test/api/team/invitation-info?token=tok_abc',
            )
        })
    })

    it('succeeds and redirects to /chat even when localStorage.setItem throws SecurityError', async () => {
        vi.useFakeTimers({ shouldAdvanceTime: true })
        useAuthMock.mockReturnValue({ isLoaded: true, isSignedIn: true, signOut: vi.fn() })
        useUserMock.mockReturnValue({
            user: { primaryEmailAddress: { emailAddress: 'alex@acme.io' } },
        })

        vi.spyOn(global, 'fetch').mockResolvedValue(
            new Response(JSON.stringify(INVITE_INFO), { status: 200 }),
        )
        apiRequestMock.mockResolvedValueOnce({
            workspace_id: 'ws-acme',
            workspace_name: 'Acme Engineering',
            role: 'Editor',
            already_member: false,
        })
        vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
            const err = new Error('Storage is blocked')
            err.name = 'SecurityError'
            throw err
        })

        renderPage()

        expect(await screen.findByText("You're in!")).toBeInTheDocument()
        expect(screen.queryByText('Could not accept invitation')).toBeNull()

        await act(async () => {
            vi.advanceTimersByTime(1500)
        })
        expect(routerPushMock).toHaveBeenCalledWith('/chat')
    })

    it('shows a Retry button on transient accept errors for matching email and re-invokes acceptance on click', async () => {
        useAuthMock.mockReturnValue({ isLoaded: true, isSignedIn: true, signOut: vi.fn() })
        useUserMock.mockReturnValue({
            user: { primaryEmailAddress: { emailAddress: 'alex@acme.io' } },
        })

        vi.spyOn(global, 'fetch').mockResolvedValue(
            new Response(JSON.stringify(INVITE_INFO), { status: 200 }),
        )
        apiRequestMock
            .mockRejectedValueOnce(new Error('503 Service Unavailable'))
            .mockResolvedValueOnce({
                workspace_id: 'ws-acme',
                workspace_name: 'Acme Engineering',
                role: 'Editor',
                already_member: false,
            })

        renderPage()

        const retryButton = await screen.findByTestId('accept-invite-retry')
        expect(screen.getByText('503 Service Unavailable')).toBeInTheDocument()
        expect(screen.queryByTestId('accept-invite-sign-out')).toBeNull()
        expect(apiRequestMock).toHaveBeenCalledTimes(1)

        fireEvent.click(retryButton)

        expect(await screen.findByText("You're in!")).toBeInTheDocument()
        expect(apiRequestMock).toHaveBeenCalledTimes(2)
    })

    it('renders SignUpInvitationState without an outer bordered Shell card wrapper', async () => {
        useAuthMock.mockReturnValue({ isLoaded: true, isSignedIn: false, signOut: vi.fn() })
        useUserMock.mockReturnValue({ user: null })

        vi.spyOn(global, 'fetch').mockResolvedValue(
            new Response(JSON.stringify(INVITE_INFO), { status: 200 }),
        )

        const { container } = renderPage()

        expect(await screen.findByTestId('clerk-sign-up')).toBeInTheDocument()
        expect(screen.getByRole('heading', { name: 'Join Acme Engineering' })).toBeInTheDocument()
        expect(screen.getByRole('link', { name: /back to chat/i })).toHaveAttribute('href', '/chat')
        // Verify Clerk SignUp is not wrapped inside Shell's bordered p-8 card container
        expect(container.querySelector('.p-8.border')).toBeNull()
        expect(container.querySelector('.bg-card.border.border-border.rounded-md.p-8')).toBeNull()
    })

    it('uses unified sign-out teardown when switching accounts on email mismatch', async () => {
        useAuthMock.mockReturnValue({ isLoaded: true, isSignedIn: true, signOut: vi.fn() })
        useClerkSignOutMock.mockResolvedValueOnce(undefined)
        useUserMock.mockReturnValue({
            user: { primaryEmailAddress: { emailAddress: 'other@acme.io' } },
        })
        window.localStorage.setItem('last_active_workspace', 'ws-old')
        useMissionStore.getState().setActivePlanningMissionId('mission-99')

        vi.spyOn(global, 'fetch').mockResolvedValue(
            new Response(JSON.stringify(INVITE_INFO), { status: 200 }),
        )
        apiRequestMock.mockRejectedValueOnce(new Error('Email mismatch'))

        renderPage()

        const switchBtn = await screen.findByTestId('accept-invite-sign-out')
        fireEvent.click(switchBtn)

        await waitFor(() => {
            expect(useClerkSignOutMock).toHaveBeenCalledWith({
                redirectUrl: '/accept-invitation?token=tok_abc',
            })
        })
        expect(window.localStorage.getItem('last_active_workspace')).toBeNull()
        expect(useMissionStore.getState().activePlanningMissionId).toBeNull()
    })
})
