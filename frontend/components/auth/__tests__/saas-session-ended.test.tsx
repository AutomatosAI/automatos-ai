/**
 * SaaS session-ended modal and ClerkApiClientProvider 401 listener tests.
 *
 * Verifies:
 * - safeRelativeRedirectPath rejects open redirects and sign-in loops.
 * - SaasSessionEndedDialog renders non-dismissible Studio-styled AlertDialog, saves chat draft,
 *   and navigates to `/sign-in?redirect_url=<safe relative path>`.
 * - ClerkApiClientProvider opens the modal once on 401 while keeping children mounted,
 *   coalesces concurrent 401s, suppresses on sign-in and public routes, and syncs chat draft ownership.
 */
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => ({
  pathname: '/chat/thread-1' as string | null,
  auth: {
    getToken: vi.fn(async () => 'tok-123'),
    isLoaded: true,
    userId: 'user_alice' as string | null | undefined,
  },
  setClerkTokenGetter: vi.fn(),
}))

vi.mock('@clerk/nextjs', () => ({
  useAuth: () => mocks.auth,
}))
vi.mock('next/navigation', () => ({
  usePathname: () => mocks.pathname,
}))
vi.mock('@/lib/auth-edition', () => ({
  isSaaS: true,
  isLocal: false,
  isEnterprise: false,
  authEdition: 'saas',
  resolveEdition: () => 'saas',
}))
vi.mock('@/lib/edition-name', () => ({
  isEnterprise: false,
  resolveEdition: () => 'saas',
}))
vi.mock('@/lib/api-client', () => ({
  apiClient: {
    setClerkTokenGetter: mocks.setClerkTokenGetter,
  },
}))

import {
  SaasSessionEndedDialog,
  saasSignInRedirectUrl,
  safeRelativeRedirectPath,
} from '@/components/auth/saas-session-ended-dialog'
import { ClerkApiClientProvider } from '@/components/clerk-api-client-provider'
import { reportUnauthorized } from '@/lib/api-unauthorized'
import { DRAFT_STORAGE_KEY, setDraftOwner, useKeptChatDraft } from '@/lib/enterprise/kept-chat-draft'
import { SESSION_ENDED_BODY, SESSION_ENDED_TITLE, SIGN_IN_AGAIN } from '@/lib/enterprise/messages'

afterEach(() => {
  cleanup()
  window.sessionStorage.clear()
  setDraftOwner(null)
  mocks.pathname = '/chat/thread-1'
  mocks.auth.isLoaded = true
  mocks.auth.userId = 'user_alice'
  vi.clearAllMocks()
})

describe('safeRelativeRedirectPath & saasSignInRedirectUrl', () => {
  it('accepts safe relative paths with query strings', () => {
    expect(safeRelativeRedirectPath('/chat/abc?tab=files')).toBe('/chat/abc?tab=files')
    expect(safeRelativeRedirectPath('/agents')).toBe('/agents')
    expect(saasSignInRedirectUrl('/chat/abc?tab=files')).toBe(
      '/sign-in?redirect_url=%2Fchat%2Fabc%3Ftab%3Dfiles',
    )
  })

  it.each([
    '',
    null,
    undefined,
    'https://evil.example/steal',
    'http://evil.example',
    '//evil.example/path',
    '/\\evil.example',
    'javascript:alert(1)',
    '/chat\n/evil',
    '/chat /evil',
    '/sign-in',
    '/sign-in/factor-one',
  ])('rejects unsafe or loop redirect %j and falls back to /', (badPath) => {
    expect(safeRelativeRedirectPath(badPath)).toBe('/')
    expect(saasSignInRedirectUrl(badPath)).toBe('/sign-in?redirect_url=%2F')
  })
})

describe('SaasSessionEndedDialog', () => {
  it('saves unsent chat draft and navigates to /sign-in with encoded relative redirect_url', () => {
    window.history.replaceState(null, '', '/chat/room-42?panel=notes')
    setDraftOwner('user_alice')
    renderHook(() => useKeptChatDraft('unsent SaaS message', vi.fn()))

    const navigate = vi.fn()
    render(<SaasSessionEndedDialog navigate={navigate} />)

    expect(screen.getByText(SESSION_ENDED_TITLE)).toBeTruthy()
    expect(screen.getByText(SESSION_ENDED_BODY)).toBeTruthy()

    // Pressing Escape must not dismiss the modal
    fireEvent.keyDown(document.activeElement ?? document.body, { key: 'Escape' })
    expect(screen.getByText(SESSION_ENDED_TITLE)).toBeTruthy()

    const button = screen.getByRole('button', { name: SIGN_IN_AGAIN })
    fireEvent.click(button)
    // Repeated clicks must not fire duplicate navigations
    fireEvent.click(button)

    expect(navigate).toHaveBeenCalledTimes(1)
    expect(navigate).toHaveBeenCalledWith('/sign-in?redirect_url=%2Fchat%2Froom-42%3Fpanel%3Dnotes')

    const stored = JSON.parse(window.sessionStorage.getItem(DRAFT_STORAGE_KEY) ?? '{}')
    expect(stored.text).toBe('unsent SaaS message')
    expect(stored.owner).toBe('user_alice')
  })
})

describe('ClerkApiClientProvider SaaS 401 listener', () => {
  it('opens the modal once on 401 on a protected route while keeping children mounted', () => {
    render(
      <ClerkApiClientProvider>
        <div data-testid="workspace-page">Active workspace</div>
      </ClerkApiClientProvider>,
    )

    expect(screen.queryByText(SESSION_ENDED_TITLE)).toBeNull()

    // Multiple concurrent 401s coalesce into a single dialog instance
    act(() => {
      reportUnauthorized({ detail: 'Token expired' })
      reportUnauthorized({ detail: 'Token expired' })
      reportUnauthorized(undefined)
    })

    expect(screen.getByTestId('workspace-page')).toBeTruthy()
    expect(screen.getAllByText(SESSION_ENDED_TITLE)).toHaveLength(1)
    expect(screen.getByRole('button', { name: SIGN_IN_AGAIN })).toBeTruthy()
  })

  it.each(['/sign-in', '/sign-in/factor-one', '/marketplace', '/verify', '/verify/abc', '/safe-mode'])(
    'suppresses the modal on public or sign-in route %s',
    (route) => {
      mocks.pathname = route
      render(
        <ClerkApiClientProvider>
          <div>Public content</div>
        </ClerkApiClientProvider>,
      )

      act(() => {
        reportUnauthorized({ detail: 'Not authenticated' })
      })

      expect(screen.queryByText(SESSION_ENDED_TITLE)).toBeNull()
    },
  )

  it('retains draft owner while session-ended modal is open even if Clerk clears userId', () => {
    const { rerender } = render(
      <ClerkApiClientProvider>
        <div>Workspace</div>
      </ClerkApiClientProvider>,
    )

    renderHook(() => useKeptChatDraft('my in-progress prompt', vi.fn()))

    act(() => {
      reportUnauthorized({ detail: 'Session expired' })
    })

    // Simulate Clerk transitioning userId to null after expiry
    mocks.auth = { ...mocks.auth, userId: null }
    rerender(
      <ClerkApiClientProvider>
        <div>Workspace</div>
      </ClerkApiClientProvider>,
    )

    expect(screen.getByText(SESSION_ENDED_TITLE)).toBeTruthy()
    // Clicking Sign in again should still save the draft for user_alice
    const assignSpy = vi.spyOn(window, 'location', 'get').mockReturnValue({
      ...window.location,
      pathname: '/chat/thread-1',
      search: '',
      assign: vi.fn(),
    } as unknown as Location)

    fireEvent.click(screen.getByRole('button', { name: SIGN_IN_AGAIN }))

    const stored = JSON.parse(window.sessionStorage.getItem(DRAFT_STORAGE_KEY) ?? '{}')
    expect(stored.text).toBe('my in-progress prompt')
    expect(stored.owner).toBe('user_alice')
    assignSpy.mockRestore()
  })
})
