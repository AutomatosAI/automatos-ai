/**
 * PRD-277 US-501, US-502 — the enterprise session provider on public pages, when the session
 * ends, and the role it hands the app.
 *
 *   - A public page (lib/public-routes.ts, the middleware's own list) is never sent to sign in: a
 *     401 from who-am-I there leaves it rendered; a page that needs a person still goes to sign in.
 *   - Any 401 from the app's own API opens "Your session ended", with the reason's words when the
 *     API's `session_ended` gave one.
 *   - The dialog's button keeps the chat box's text, for the person signed in, and goes to the
 *     API's start address, bringing them back to this page.
 *   - RoleProvider in enterprise reads the install role from `/me`.
 *   - The provider puts the session fetch over `window.fetch` and takes it off when it unmounts.
 *   - Sign-out removes the kept draft, and goes only to a plain `https:` end-session address.
 */
import type { ReactNode } from 'react'
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), setClerkTokenGetter: vi.fn() }))
const nav = vi.hoisted(() => ({ pathname: '/chat' }))
const toastMock = vi.hoisted(() => ({ info: vi.fn() }))

vi.mock('@/lib/edition-name', () => ({ isEnterprise: true, resolveEdition: () => 'enterprise' }))
vi.mock('@clerk/nextjs', () => ({
  useAuth: vi.fn(), useUser: vi.fn(), useSession: vi.fn(), useOrganization: vi.fn(), useClerk: vi.fn(),
}))
vi.mock('@/lib/api-client', () => ({ apiClient: { ...api, getBaseUrl: () => '' } }))
vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))
vi.mock('sonner', () => ({ toast: toastMock }))

import { EnterpriseSessionProvider } from '@/components/enterprise/enterprise-session-provider'
import { SessionEndedDialog } from '@/components/enterprise/session-ended-dialog'
import { RoleProvider, useSystemRole } from '@/contexts/role-context'
import { reportUnauthorized } from '@/lib/api-unauthorized'
import { SIGN_IN_START_PATH, safeEndSessionAddress, type WhoAmI } from '@/lib/enterprise/auth-api'
import { DRAFT_STORAGE_KEY, keepChatDraft, setDraftOwner, useKeptChatDraft } from '@/lib/enterprise/kept-chat-draft'
import {
  SESSION_ENDED_BODY,
  SESSION_ENDED_REASONS,
  SESSION_ENDED_TITLE,
  SIGN_IN_AGAIN,
  STEP_UP_CONFIRMED_TOAST,
  UNREACHABLE_TITLE,
} from '@/lib/enterprise/messages'
import { EnterpriseSessionContext, signOutOfEnterprise, type EnterpriseSession } from '@/lib/enterprise/session-context'
import {
  STEP_UP_RETURN_STORAGE_KEY,
  STEP_UP_RETURN_TTL_MS,
  markStepUpPending,
  useEnterpriseStepUp,
} from '@/lib/enterprise/step-up'
import { pageGateOf, signInPageFor, useSessionState } from '@/lib/enterprise/use-session-state'

const WS_A = '00000000-0000-0000-0000-00000000000a'

const AUTH_TIME_BEFORE = '2026-12-02T11:00:00+00:00'
const AUTH_TIME_AFTER = '2026-12-02T11:05:00+00:00'

function who(
  role: WhoAmI['person']['system_role'] = 'user',
  overrides?: { id?: number; authTime?: string | number | null },
): WhoAmI {
  return {
    edition: 'enterprise',
    person: { id: overrides?.id ?? 7, email: 'ada@example.test', name: 'Ada Example', system_role: role },
    session: { auth_time: overrides?.authTime ?? AUTH_TIME_BEFORE },
    workspaces: [{ id: WS_A, name: 'Research', role: 'editor' }],
    in_no_workspace: false,
    default_workspace_id: null,
  }
}

const unauthorized = () => Object.assign(new Error('HTTP 401: Unauthorized'), { body: { detail: 'Not authenticated' } })

afterEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  setDraftOwner(null)
  nav.pathname = '/chat'
  vi.clearAllMocks()
})

describe('public pages stay public', () => {
  it("reads the middleware's own list", () => {
    expect([
      '/marketplace', '/verify/abc', '/go/pair', '/safe-mode', '/sign-in/x',
      '/agents', '/verify-email', '/safe-mode/test', '/safe-mode-other',
    ].map(pageGateOf)).toEqual([
      'public', 'public', 'public', 'public', 'sign-in',
      'protected', 'protected', 'protected', 'protected',
    ])
  })

  it('a 401 from who-am-I on a public page sends nobody to sign in; a protected page still does', async () => {
    window.history.replaceState(null, '', '/agents')
    api.get.mockRejectedValue(unauthorized())
    const navigate = vi.fn()
    const { result, rerender } = renderHook(({ path }) => useSessionState(path, navigate), { initialProps: { path: '/marketplace' } })
    await waitFor(() => expect(result.current.load).toBe('signed-out'))
    expect(navigate).not.toHaveBeenCalled()

    rerender({ path: '/agents' })
    await waitFor(() => expect(navigate).toHaveBeenCalledWith(signInPageFor('/agents')))
  })

  it('renders a public page signed out, with no notice over it', async () => {
    nav.pathname = '/marketplace'
    api.get.mockRejectedValue(unauthorized())
    render(<EnterpriseSessionProvider><p>the shop window</p></EnterpriseSessionProvider>)
    expect(screen.getByText('the shop window')).toBeTruthy()
    await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/v1/auth/me'))
    expect(screen.getByText('the shop window')).toBeTruthy()
  })

  it.each(['/go/pair', '/verify', '/verify/abc', '/safe-mode'])('skips GET /api/v1/auth/me and logs zero errors on stateless route %s', (path) => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    try {
      nav.pathname = path
      api.get.mockRejectedValue(new Error('network down'))
      render(<EnterpriseSessionProvider><p>stateless page</p></EnterpriseSessionProvider>)
      expect(screen.getByText('stateless page')).toBeTruthy()
      expect(api.get).not.toHaveBeenCalled()
      expect(errorSpy).not.toHaveBeenCalled()
      expect(screen.queryByText(UNREACHABLE_TITLE)).toBeNull()
      expect(screen.queryByText(SESSION_ENDED_TITLE)).toBeNull()
    } finally {
      errorSpy.mockRestore()
    }
  })

  it('suppresses SessionEndedDialog on /safe-mode even when a 401 fires without probing /api/v1/auth/me', async () => {
    nav.pathname = '/safe-mode'
    render(<EnterpriseSessionProvider><p>safe mode recovery</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('safe mode recovery')).toBeTruthy()
    expect(api.get).not.toHaveBeenCalled()

    act(() => reportUnauthorized({ detail: { code: 'session_ended', reason: 'expired' } }))
    expect(screen.getByText('safe mode recovery')).toBeTruthy()
    expect(screen.queryByText(SESSION_ENDED_TITLE)).toBeNull()
  })

  it('asks who-am-I when navigating from a stateless route to a session-aware or protected route', async () => {
    api.get.mockRejectedValue(unauthorized())
    const navigate = vi.fn()
    const { rerender } = renderHook(({ path }) => useSessionState(path, navigate), { initialProps: { path: '/go/pair' } })
    expect(api.get).not.toHaveBeenCalled()

    rerender({ path: '/marketplace' })
    await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/v1/auth/me'))
  })

  it.each(['/accept-invitation', '/sign-up', '/reset-password', '/sso-callback'])(
    'skips GET /api/v1/auth/me and logs zero errors on Enterprise SaaS-only route %s',
    (path) => {
      const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
      try {
        nav.pathname = path
        api.get.mockRejectedValue(new Error('network down'))
        render(<EnterpriseSessionProvider><p>saas only notice</p></EnterpriseSessionProvider>)
        expect(screen.getByText('saas only notice')).toBeTruthy()
        expect(api.get).not.toHaveBeenCalled()
        expect(errorSpy).not.toHaveBeenCalled()
        expect(screen.queryByText(UNREACHABLE_TITLE)).toBeNull()
        expect(screen.queryByText(SESSION_ENDED_TITLE)).toBeNull()
      } finally {
        errorSpy.mockRestore()
      }
    },
  )

  it('probes GET /api/v1/auth/me when navigating from /accept-invitation to /marketplace or /agents', async () => {
    window.history.replaceState(null, '', '/agents')
    api.get.mockRejectedValue(unauthorized())
    const navigate = vi.fn()
    const { result, rerender } = renderHook(({ path }) => useSessionState(path, navigate), {
      initialProps: { path: '/accept-invitation' },
    })
    expect(api.get).not.toHaveBeenCalled()

    rerender({ path: '/marketplace' })
    await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/v1/auth/me'))
    await waitFor(() => expect(result.current.load).toBe('signed-out'))
    expect(navigate).not.toHaveBeenCalled()

    rerender({ path: '/agents' })
    await waitFor(() => expect(navigate).toHaveBeenCalledWith(signInPageFor('/agents')))
  })

  it.each(['/admin/workspaces', '/admin/plugins', '/dev/reset-onboarding'])(
    'still probes GET /api/v1/auth/me on protected Enterprise SaaS-only route %s',
    async (path) => {
      window.history.replaceState(null, '', path)
      api.get.mockRejectedValueOnce(unauthorized())
      const navigate = vi.fn()
      renderHook(() => useSessionState(path, navigate))
      await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/v1/auth/me'))
      await waitFor(() => expect(navigate).toHaveBeenCalledWith(signInPageFor(path)))

      api.get.mockResolvedValueOnce(who())
      nav.pathname = path
      render(<EnterpriseSessionProvider><p>saas only notice</p></EnterpriseSessionProvider>)
      expect(await screen.findByText('saas only notice')).toBeTruthy()
    },
  )
})

describe('"Your session ended"', () => {
  it('opens on any 401 from the API, with the general words when the API says nothing more', async () => {
    api.get.mockResolvedValue(who())
    render(<EnterpriseSessionProvider><p>the app</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('the app')).toBeTruthy()

    act(() => reportUnauthorized(undefined))
    expect(await screen.findByText(SESSION_ENDED_TITLE)).toBeTruthy()
    expect(screen.getByText(SESSION_ENDED_BODY)).toBeTruthy()
  })

  it("says why when the API's session_ended gave a reason", async () => {
    api.get.mockResolvedValue(who())
    render(<EnterpriseSessionProvider><p>the app</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('the app')).toBeTruthy()

    act(() => reportUnauthorized({ detail: { code: 'session_ended', reason: 'expired', message: 'Your session has ended.' } }))
    expect(await screen.findByText(`${SESSION_ENDED_REASONS.expired} ${SESSION_ENDED_BODY}`)).toBeTruthy()
  })

  it("its button keeps the chat box's text for the person and goes to the API's start address", () => {
    window.history.replaceState(null, '', '/chat/abc?tab=files')
    setDraftOwner('7')
    renderHook(() => useKeptChatDraft('half a question', vi.fn()))
    const navigate = vi.fn()
    render(<SessionEndedDialog navigate={navigate} />)

    fireEvent.click(screen.getByText(SIGN_IN_AGAIN))

    const kept = JSON.parse(window.sessionStorage.getItem(DRAFT_STORAGE_KEY) ?? '{}')
    expect([kept.text, kept.owner]).toEqual(['half a question', '7'])
    const target = new URL(navigate.mock.calls[0][0], 'https://automatos.example.test')
    expect(target.pathname).toBe(SIGN_IN_START_PATH)
    expect(target.searchParams.get('return_to')).toBe('/chat/abc?tab=files')
  })
})

describe('the session and the app', () => {
  it("RoleProvider reads the install role from /me's system_role", async () => {
    api.get.mockResolvedValue(who('admin'))
    const seen: Array<{ role: string; admin: boolean; loading: boolean }> = []
    function Probe() {
      const { systemRole, isAdmin, isLoading } = useSystemRole()
      seen.push({ role: systemRole, admin: isAdmin, loading: isLoading })
      return null
    }
    render(<EnterpriseSessionProvider><RoleProvider><Probe /></RoleProvider></EnterpriseSessionProvider>)
    await waitFor(() => expect(seen[seen.length - 1]).toEqual({ role: 'admin', admin: true, loading: false }))
    expect(api.get).toHaveBeenCalledWith('/api/v1/auth/me')
  })

  it('names the signed-in person as the owner of any kept draft, removing one another person typed', async () => {
    keepChatDraft('not yours', window.sessionStorage, Date.now(), '8')
    api.get.mockResolvedValue(who())
    render(<EnterpriseSessionProvider><p>the app</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('the app')).toBeTruthy()
    expect(window.sessionStorage.getItem(DRAFT_STORAGE_KEY)).toBeNull()
  })

  it('puts the session fetch over window.fetch, and takes it off when it unmounts', async () => {
    const before = window.fetch
    const original = vi.fn(async () => new Response('{}')) as unknown as typeof fetch
    window.fetch = original
    api.get.mockResolvedValue(who())
    const view = render(<EnterpriseSessionProvider><p>the app</p></EnterpriseSessionProvider>)
    expect(window.fetch).not.toBe(original)
    await screen.findByText('the app')

    view.unmount()
    expect(window.fetch).toBe(original)
    window.fetch = before
  })

  it('shows a confirmation toast once when the same person returns with an advanced auth_time', async () => {
    markStepUpPending({ ownerId: 7, beforeAuthTime: AUTH_TIME_BEFORE }, window.sessionStorage, Date.now())
    api.get.mockResolvedValue(who('admin', { id: 7, authTime: AUTH_TIME_AFTER }))
    render(<EnterpriseSessionProvider><p>the app</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('the app')).toBeTruthy()
    expect(toastMock.info).toHaveBeenCalledTimes(1)
    expect(toastMock.info).toHaveBeenCalledWith(STEP_UP_CONFIRMED_TOAST)
    expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
  })

  it('does not toast and clears the marker on Back/Cancel when auth_time did not advance', async () => {
    markStepUpPending({ ownerId: 7, beforeAuthTime: AUTH_TIME_BEFORE }, window.sessionStorage, Date.now())
    api.get.mockResolvedValue(who('admin', { id: 7, authTime: AUTH_TIME_BEFORE }))
    render(<EnterpriseSessionProvider><p>the app</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('the app')).toBeTruthy()
    expect(toastMock.info).not.toHaveBeenCalled()
    expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
  })

  it('does not toast and clears the marker when a different user signs in', async () => {
    markStepUpPending({ ownerId: 7, beforeAuthTime: AUTH_TIME_BEFORE }, window.sessionStorage, Date.now())
    api.get.mockResolvedValue(who('admin', { id: 8, authTime: AUTH_TIME_AFTER }))
    render(<EnterpriseSessionProvider><p>the app</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('the app')).toBeTruthy()
    expect(toastMock.info).not.toHaveBeenCalled()
    expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
  })

  it('does not toast when the step-up marker has expired or on /sign-in after a refusal', async () => {
    markStepUpPending(
      { ownerId: 7, beforeAuthTime: AUTH_TIME_BEFORE },
      window.sessionStorage,
      Date.now() - STEP_UP_RETURN_TTL_MS - 1000,
    )
    api.get.mockResolvedValue(who('admin', { id: 7, authTime: AUTH_TIME_AFTER }))
    const view = render(<EnterpriseSessionProvider><p>the app</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('the app')).toBeTruthy()
    expect(toastMock.info).not.toHaveBeenCalled()
    expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
    view.unmount()

    nav.pathname = '/sign-in'
    markStepUpPending({ ownerId: 7, beforeAuthTime: AUTH_TIME_BEFORE }, window.sessionStorage, Date.now())
    render(<EnterpriseSessionProvider><p>sign in page</p></EnterpriseSessionProvider>)
    expect(await screen.findByText('sign in page')).toBeTruthy()
    expect(toastMock.info).not.toHaveBeenCalled()
    expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
  })
})

describe('signing out', () => {
  it('removes the kept draft and any pending step-up marker', async () => {
    keepChatDraft('half a question', window.sessionStorage, Date.now(), '7')
    markStepUpPending({ ownerId: 7, beforeAuthTime: AUTH_TIME_BEFORE }, window.sessionStorage, Date.now())
    api.post.mockResolvedValue(null)
    const navigate = vi.fn()
    void signOutOfEnterprise(navigate)
    await waitFor(() => expect(navigate).toHaveBeenCalledWith('/sign-in'))
    expect(window.sessionStorage.getItem(DRAFT_STORAGE_KEY)).toBeNull()
    expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
  })

  it.each([
    'javascript:alert(1)',
    'http://idp.example.test/logout',
    'https:idp.example.test/logout',
    'https://' + 'someone' + ':' + 'x' + '@idp.example.test/logout',
    'https://@idp.example.test/logout',
    'https://idp.example.test/log out',
    'https://idp.example.test/\nlogout',
    ' https://idp.example.test/logout',
    '//idp.example.test/logout',
    'https://',
    'https://idp.example.test\\@elsewhere.example.test/',
  ])('goes to the sign-in page, not to %j', async (address) => {
    expect(safeEndSessionAddress(address)).toBeNull()
    api.post.mockResolvedValueOnce({ redirect_to: address })
    const navigate = vi.fn()
    void signOutOfEnterprise(navigate)
    await waitFor(() => expect(navigate).toHaveBeenCalledWith('/sign-in'))
  })

  it("goes to a plain https end-session address as the URL reads it", () => {
    expect(safeEndSessionAddress('https://idp.example.test/logout?state=x')).toBe('https://idp.example.test/logout?state=x')
    expect(safeEndSessionAddress('HTTPS://IdP.Example.Test/logout')).toBe('https://idp.example.test/logout')
    expect(safeEndSessionAddress(42)).toBeNull()
  })
})

describe('useEnterpriseStepUp hook wiring', () => {
  const stepUpRefusal = () =>
    Object.assign(new Error('Confirm it is you'), {
      status: 403,
      body: {
        code: 'step_up_required',
        detail: 'Confirm it is you',
        step_up: { start: `${SIGN_IN_START_PATH}?step_up=1`, max_age_minutes: 10 },
      },
    })

  function stubLocationAssign() {
    const original = window.location
    const assign = vi.fn()
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: { pathname: '/team', search: '?tab=people', assign },
    })
    return {
      assign,
      restore: () => Object.defineProperty(window, 'location', { configurable: true, value: original }),
    }
  }

  it('stores { ownerId, beforeAuthTime, expiresAt } and redirects on 403 step_up_required', async () => {
    const loc = stubLocationAssign()
    try {
      const current = who('admin', { id: 7, authTime: AUTH_TIME_BEFORE })
      const sessionValue: EnterpriseSession = {
        status: 'signed-in',
        who: current,
        workspaceId: WS_A,
        signOut: vi.fn(),
      }
      const wrapper = ({ children }: { children: ReactNode }) => (
        <EnterpriseSessionContext.Provider value={sessionValue}>{children}</EnterpriseSessionContext.Provider>
      )
      const action = vi.fn().mockRejectedValue(stepUpRefusal())
      const { result } = renderHook(() => useEnterpriseStepUp(action), { wrapper })

      void result.current()
      await waitFor(() => expect(loc.assign).toHaveBeenCalledTimes(1))

      const stored = JSON.parse(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY) ?? '{}')
      expect(stored.ownerId).toBe('7')
      expect(stored.beforeAuthTime).toBe(Date.parse(AUTH_TIME_BEFORE))
      expect(typeof stored.expiresAt).toBe('number')
      const target = new URL(loc.assign.mock.calls[0][0], 'https://automatos.example.test')
      expect(target.pathname).toBe(SIGN_IN_START_PATH)
      expect(target.searchParams.get('step_up')).toBe('1')
      expect(target.searchParams.get('return_to')).toBe('/team?tab=people')
    } finally {
      loc.restore()
    }
  })

  it('fails closed and clears any stale marker when who or session.auth_time is missing', async () => {
    const loc = stubLocationAssign()
    try {
      markStepUpPending({ ownerId: 7, beforeAuthTime: AUTH_TIME_BEFORE }, window.sessionStorage, Date.now())
      const noWhoSession: EnterpriseSession = {
        status: 'loading',
        who: null,
        workspaceId: null,
        signOut: vi.fn(),
      }
      const wrapperNoWho = ({ children }: { children: ReactNode }) => (
        <EnterpriseSessionContext.Provider value={noWhoSession}>{children}</EnterpriseSessionContext.Provider>
      )
      const action1 = vi.fn().mockRejectedValue(stepUpRefusal())
      const first = renderHook(() => useEnterpriseStepUp(action1), { wrapper: wrapperNoWho })
      void first.result.current()
      await waitFor(() => expect(loc.assign).toHaveBeenCalledTimes(1))
      expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
      first.unmount()

      markStepUpPending({ ownerId: 7, beforeAuthTime: AUTH_TIME_BEFORE }, window.sessionStorage, Date.now())
      const missingAuthTime: WhoAmI = { ...who('admin', { id: 7 }), session: { auth_time: null } }
      const noAuthTimeSession: EnterpriseSession = {
        status: 'signed-in',
        who: missingAuthTime,
        workspaceId: WS_A,
        signOut: vi.fn(),
      }
      const wrapperNoAuthTime = ({ children }: { children: ReactNode }) => (
        <EnterpriseSessionContext.Provider value={noAuthTimeSession}>{children}</EnterpriseSessionContext.Provider>
      )
      const action2 = vi.fn().mockRejectedValue(stepUpRefusal())
      const second = renderHook(() => useEnterpriseStepUp(action2), { wrapper: wrapperNoAuthTime })
      void second.result.current()
      await waitFor(() => expect(loc.assign).toHaveBeenCalledTimes(2))
      expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
    } finally {
      loc.restore()
    }
  })
})
