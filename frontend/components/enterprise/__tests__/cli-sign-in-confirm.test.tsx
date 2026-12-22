import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const mockParams = vi.fn<() => URLSearchParams>()

vi.mock('next/navigation', () => ({
  useSearchParams: () => mockParams(),
}))

vi.mock('@/lib/edition-name', () => ({
  isEnterprise: true,
}))

import { CliSignInConfirm } from '../cli-sign-in-confirm'

const VALID_CHALLENGE = 'A'.repeat(43)
const VALID_STATE = 'state_token_1234567890'
const VALID_REDIRECT = 'http://127.0.0.1:54321/callback'

describe('CliSignInConfirm', () => {
  const fetchSpy = vi.fn()
  let storage: Record<string, string>

  beforeEach(() => {
    storage = { last_active_workspace: '11111111-1111-1111-1111-111111111111' }
    vi.stubGlobal('fetch', fetchSpy)
    Object.defineProperty(window, 'localStorage', {
      configurable: true,
      value: {
        getItem: (k: string) => storage[k] ?? null,
        setItem: (k: string, v: string) => { storage[k] = v },
        removeItem: (k: string) => { delete storage[k] },
        clear: () => { storage = {} },
      },
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.resetAllMocks()
  })

  it('rejects missing params and redirect_uri containing userinfo', () => {
    mockParams.mockReturnValue(
      new URLSearchParams({
        code_challenge: VALID_CHALLENGE,
        code_challenge_method: 'S256',
        redirect_uri: 'http://user:pass@127.0.0.1:54321/callback',
        state: VALID_STATE,
      }),
    )
    render(<CliSignInConfirm />)
    expect(screen.getByRole('alert')).toHaveTextContent(/missing required PKCE or loopback/i)
    expect(screen.queryByRole('button', { name: /continue/i })).not.toBeInTheDocument()
  })

  it('sends credentials include, CSRF header, and X-Workspace-ID on Continue', async () => {
    mockParams.mockReturnValue(
      new URLSearchParams({
        code_challenge: VALID_CHALLENGE,
        code_challenge_method: 'S256',
        redirect_uri: VALID_REDIRECT,
        state: VALID_STATE,
      }),
    )
    fetchSpy.mockResolvedValueOnce(
      new Response(JSON.stringify({ redirect_url: `${VALID_REDIRECT}?code=abc&state=${VALID_STATE}` }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    const assignSpy = vi.fn()
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: { ...window.location, assign: assignSpy },
    })

    render(<CliSignInConfirm />)
    expect(screen.getByText('127.0.0.1:54321')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))

    await waitFor(() => expect(fetchSpy).toHaveBeenCalledTimes(1))
    const [, init] = fetchSpy.mock.calls[0] as [string, RequestInit]
    expect(init.method).toBe('POST')
    expect(init.credentials).toBe('include')
    const headers = init.headers as Record<string, string>
    expect(headers['X-Automatos-CSRF']).toBe('1')
    expect(headers['X-Workspace-ID']).toBe('11111111-1111-1111-1111-111111111111')
    await waitFor(() =>
      expect(assignSpy).toHaveBeenCalledWith(`${VALID_REDIRECT}?code=abc&state=${VALID_STATE}`),
    )
  })
})
