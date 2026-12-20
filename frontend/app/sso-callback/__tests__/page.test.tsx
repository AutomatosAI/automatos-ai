/**
 * Tests for `/sso-callback` loading shell, error handling, edition gating, and
 * validated relative `redirect_url` preservation.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import React from 'react'
import { getSafeRedirectUrl } from '@/lib/safe-redirect'

type CapturedCallbackProps = Record<string, unknown>

const { redirectMock, searchParamsRef, callbackPropsMock, shouldThrowRef } = vi.hoisted(() => ({
  redirectMock: vi.fn((to: string) => {
    throw new Error(`NEXT_REDIRECT:${to}`)
  }),
  searchParamsRef: { current: new URLSearchParams('') },
  callbackPropsMock: vi.fn<(props: CapturedCallbackProps) => void>(),
  shouldThrowRef: { current: false },
}))

vi.mock('next/navigation', () => ({
  redirect: redirectMock,
  useSearchParams: () => searchParamsRef.current,
}))

vi.mock('next/link', () => ({
  default: ({ href, children, className }: { href: string; children: React.ReactNode; className?: string }) => (
    <a href={href} className={className}>
      {children}
    </a>
  ),
}))

vi.mock('@clerk/nextjs', () => ({
  AuthenticateWithRedirectCallback: (props: CapturedCallbackProps) => {
    if (shouldThrowRef.current) {
      throw new Error('Clerk callback failure')
    }
    callbackPropsMock(props)
    return <div data-testid="clerk-sso-callback" />
  },
}))

async function loadSSOCallbackPage(edition: 'saas' | 'local' | 'enterprise') {
  vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', edition)
  const mod = await import('@/app/sso-callback/page')
  return mod.default
}

beforeEach(() => {
  redirectMock.mockClear()
  callbackPropsMock.mockClear()
  searchParamsRef.current = new URLSearchParams('')
  shouldThrowRef.current = false
})

afterEach(() => {
  cleanup()
  vi.unstubAllEnvs()
  vi.resetModules()
  vi.restoreAllMocks()
})

describe('getSafeRedirectUrl', () => {
  it.each([
    ['/marketplace?tab=agents&item=foo', '/marketplace?tab=agents&item=foo'],
    ['/tools?app=github', '/tools?app=github'],
    ['/chat#section', '/chat#section'],
    ['/', '/'],
  ])('preserves safe relative path %s', (input, expected) => {
    expect(getSafeRedirectUrl(input)).toBe(expected)
  })

  it.each([
    [null],
    [undefined],
    [''],
    ['https://evil.example/phish'],
    ['http://evil.example'],
    ['//evil.example/path'],
    ['///evil.example'],
    ['/\\evil.example'],
    ['javascript:alert(1)'],
    ['marketplace'],
    ['/chat\r\nSet-Cookie: a=b'],
  ])('rejects unsafe redirect_url %s and falls back to "/"', (input) => {
    expect(getSafeRedirectUrl(input)).toBe('/')
  })
})

describe('/sso-callback page', () => {
  it('renders a themed loading shell defaulting to /sign-in primary and /sign-up secondary links', async () => {
    const SSOCallbackPage = await loadSSOCallbackPage('saas')
    const { container } = render(<SSOCallbackPage />)

    expect(container.firstChild).toHaveClass('min-h-screen', 'bg-background')
    expect(screen.getByRole('heading', { name: 'Completing sign-in...' })).toBeInTheDocument()
    expect(screen.getByText('Please wait while we finish authenticating your account.')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Try signing in again' })).toHaveAttribute('href', '/sign-in')
    expect(screen.getByRole('link', { name: 'Create an account instead' })).toHaveAttribute('href', '/sign-up')
    expect(screen.getByTestId('clerk-sso-callback')).toBeInTheDocument()

    const props = callbackPropsMock.mock.calls[0][0]
    expect(props.signInUrl).toBe('/sign-in')
    expect(props.signUpUrl).toBe('/sign-up')
    expect(props.signInFallbackRedirectUrl).toBe('/')
    expect(props.signUpFallbackRedirectUrl).toBe('/')
    expect(props).not.toHaveProperty('afterSignInUrl')
    expect(props).not.toHaveProperty('afterSignUpUrl')
    expect(props).not.toHaveProperty('redirectUrl')
  })

  it('renders sign-up loading recovery links when origin=sign-up', async () => {
    searchParamsRef.current = new URLSearchParams('origin=sign-up')
    const SSOCallbackPage = await loadSSOCallbackPage('saas')
    render(<SSOCallbackPage />)

    expect(screen.getByRole('heading', { name: 'Completing sign-up...' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Try signing up again' })).toHaveAttribute('href', '/sign-up')
    expect(screen.getByRole('link', { name: 'Back to sign in' })).toHaveAttribute('href', '/sign-in')
  })

  it.each(['https://evil.example', '//evil.example', 'admin', 'SIGN-UP', ''])(
    'rejects invalid origin %j and falls back to /sign-in recovery links',
    async (invalidOrigin) => {
      searchParamsRef.current = new URLSearchParams({ origin: invalidOrigin, error: 'access_denied' })
      const SSOCallbackPage = await loadSSOCallbackPage('saas')
      render(<SSOCallbackPage />)

      expect(screen.getByRole('link', { name: 'Try signing in again' })).toHaveAttribute('href', '/sign-in')
      expect(screen.getByRole('link', { name: 'Create an account instead' })).toHaveAttribute('href', '/sign-up')
    },
  )

  it('preserves a validated relative redirect_url via fallback redirect props', async () => {
    searchParamsRef.current = new URLSearchParams('redirect_url=%2Fmarketplace%3Ftab%3Dagents%26item%3Dalpha')
    const SSOCallbackPage = await loadSSOCallbackPage('saas')
    render(<SSOCallbackPage />)

    const props = callbackPropsMock.mock.calls[0][0]
    expect(props.signInFallbackRedirectUrl).toBe('/marketplace?tab=agents&item=alpha')
    expect(props.signUpFallbackRedirectUrl).toBe('/marketplace?tab=agents&item=alpha')
  })

  it('falls back to "/" when redirect_url is an unsafe external URL', async () => {
    searchParamsRef.current = new URLSearchParams('redirect_url=https%3A%2F%2Fevil.example%2Fsteal')
    const SSOCallbackPage = await loadSSOCallbackPage('saas')
    render(<SSOCallbackPage />)

    const props = callbackPropsMock.mock.calls[0][0]
    expect(props.signInFallbackRedirectUrl).toBe('/')
    expect(props.signUpFallbackRedirectUrl).toBe('/')
  })

  it('renders /sign-in primary and /sign-up secondary links on OAuth error with origin=sign-in or default', async () => {
    searchParamsRef.current = new URLSearchParams('error=access_denied&origin=sign-in')
    const SSOCallbackPage = await loadSSOCallbackPage('saas')
    render(<SSOCallbackPage />)

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Authentication failed' })).toBeInTheDocument()
    expect(screen.getByText('access_denied')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Try signing in again' })).toHaveAttribute('href', '/sign-in')
    expect(screen.getByRole('link', { name: 'Create an account instead' })).toHaveAttribute('href', '/sign-up')
    expect(screen.queryByTestId('clerk-sso-callback')).toBeNull()
  })

  it('renders /sign-up primary and /sign-in secondary links on OAuth error with origin=sign-up', async () => {
    searchParamsRef.current = new URLSearchParams('error=access_denied&origin=sign-up')
    const SSOCallbackPage = await loadSSOCallbackPage('saas')
    render(<SSOCallbackPage />)

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Try signing up again' })).toHaveAttribute('href', '/sign-up')
    expect(screen.getByRole('link', { name: 'Back to sign in' })).toHaveAttribute('href', '/sign-in')
  })

  it('catches callback render failures and preserves origin-aware error fallback', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    shouldThrowRef.current = true
    searchParamsRef.current = new URLSearchParams('origin=sign-up')
    const SSOCallbackPage = await loadSSOCallbackPage('saas')
    render(<SSOCallbackPage />)

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Authentication failed' })).toBeInTheDocument()
    expect(screen.getByText('Clerk callback failure')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Try signing up again' })).toHaveAttribute('href', '/sign-up')
    expect(screen.getByRole('link', { name: 'Back to sign in' })).toHaveAttribute('href', '/sign-in')
  })

  it.each(['local', 'enterprise'] as const)(
    'redirects to "/" in %s edition without mounting the callback',
    async (edition) => {
      vi.spyOn(console, 'error').mockImplementation(() => {})
      const SSOCallbackPage = await loadSSOCallbackPage(edition)

      expect(() => render(<SSOCallbackPage />)).toThrow('NEXT_REDIRECT:/')
      expect(redirectMock).toHaveBeenCalledWith('/')
      expect(callbackPropsMock).not.toHaveBeenCalled()
    },
  )
})
