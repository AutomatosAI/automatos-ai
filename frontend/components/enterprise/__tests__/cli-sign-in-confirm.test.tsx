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

  const setupValidParams = () => {
    mockParams.mockReturnValue(
      new URLSearchParams({
        code_challenge: VALID_CHALLENGE,
        code_challenge_method: 'S256',
        redirect_uri: VALID_REDIRECT,
        state: VALID_STATE,
      }),
    )
    const assignSpy = vi.fn()
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: {
        ...window.location,
        pathname: '/sign-in/cli',
        search: `?code_challenge=${VALID_CHALLENGE}&code_challenge_method=S256&redirect_uri=${encodeURIComponent(VALID_REDIRECT)}&state=${VALID_STATE}`,
        assign: assignSpy,
      },
    })
    return assignSpy
  }

  it('sends credentials include, CSRF header, and X-Workspace-ID on Continue and keeps buttons disabled during 200 redirect', async () => {
    const assignSpy = setupValidParams()
    fetchSpy.mockResolvedValueOnce(
      new Response(JSON.stringify({ redirect_url: `${VALID_REDIRECT}?code=abc&state=${VALID_STATE}` }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )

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

    expect(screen.getByRole('status')).toHaveTextContent('Authorized. Returning to Automatos CLI…')
    const buttons = screen.getAllByRole('button')
    expect(buttons).toHaveLength(2)
    expect(buttons[0]).toHaveTextContent('Redirecting…')
    expect(buttons[0]).toBeDisabled()
    expect(buttons[1]).toBeDisabled()

    fireEvent.click(buttons[0])
    expect(fetchSpy).toHaveBeenCalledTimes(1)
  })

  it('unmounts both buttons and shows cancelled status when Cancel is clicked', () => {
    const assignSpy = setupValidParams()
    render(<CliSignInConfirm />)

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    expect(screen.getByRole('status')).toHaveTextContent('CLI sign-in cancelled. You may close this tab.')
    expect(screen.queryAllByRole('button')).toHaveLength(0)
    expect(fetchSpy).not.toHaveBeenCalled()
    expect(assignSpy).not.toHaveBeenCalled()
  })

  it('keeps buttons disabled with status copy during 401 sign-in redirect', async () => {
    const assignSpy = setupValidParams()
    fetchSpy.mockResolvedValueOnce(new Response(null, { status: 401 }))

    render(<CliSignInConfirm />)
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))

    await waitFor(() => expect(assignSpy).toHaveBeenCalledTimes(1))
    expect(assignSpy.mock.calls[0][0]).toContain('/api/v1/auth/oidc/start?')
    expect(assignSpy.mock.calls[0][0]).not.toContain('step_up=1')
    expect(screen.getByRole('status')).toHaveTextContent('Redirecting to sign in…')
    for (const button of screen.getAllByRole('button')) {
      expect(button).toBeDisabled()
    }
  })

  it('keeps buttons disabled with status copy during 403 step_up_required redirect', async () => {
    const assignSpy = setupValidParams()
    fetchSpy.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: { code: 'step_up_required' } }), {
        status: 403,
        headers: { 'Content-Type': 'application/json' },
      }),
    )

    render(<CliSignInConfirm />)
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))

    await waitFor(() => expect(assignSpy).toHaveBeenCalledTimes(1))
    expect(assignSpy.mock.calls[0][0]).toContain('/api/v1/auth/oidc/start?')
    expect(assignSpy.mock.calls[0][0]).toContain('step_up=1')
    expect(screen.getByRole('status')).toHaveTextContent('Redirecting to confirm your identity…')
    for (const button of screen.getAllByRole('button')) {
      expect(button).toBeDisabled()
    }
  })

  it('returns to waiting on recoverable errors so the user can retry or cancel', async () => {
    const assignSpy = setupValidParams()
    fetchSpy
      .mockResolvedValueOnce(new Response(JSON.stringify({ code: 'forbidden' }), { status: 403 }))
      .mockResolvedValueOnce(new Response(null, { status: 500 }))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ redirect_url: 'https://evil.example/callback?code=abc' }), { status: 200 }),
      )
      .mockRejectedValueOnce(new Error('network down'))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ redirect_url: `${VALID_REDIRECT}?code=ok&state=${VALID_STATE}` }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      )

    render(<CliSignInConfirm />)

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('You do not have permission to authorize CLI sign-in.')
    expect(screen.getByRole('button', { name: 'Continue' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled()

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not authorize CLI sign-in. Start again from your terminal.')
    expect(screen.getByRole('button', { name: 'Continue' })).toBeEnabled()

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Unexpected callback response from server.')
    expect(screen.getByRole('button', { name: 'Continue' })).toBeEnabled()

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not reach the Automatos server. Try again.')
    expect(screen.getByRole('button', { name: 'Continue' })).toBeEnabled()

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }))
    await waitFor(() =>
      expect(assignSpy).toHaveBeenCalledWith(`${VALID_REDIRECT}?code=ok&state=${VALID_STATE}`),
    )
    expect(fetchSpy).toHaveBeenCalledTimes(5)
  })

  it('ignores rapid double-clicks on Continue while submitting', async () => {
    const assignSpy = setupValidParams()
    let resolveFetch!: (resp: Response) => void
    fetchSpy.mockImplementationOnce(
      () =>
        new Promise<Response>((resolve) => {
          resolveFetch = resolve
        }),
    )

    render(<CliSignInConfirm />)
    const continueBtn = screen.getByRole('button', { name: 'Continue' })
    fireEvent.click(continueBtn)
    fireEvent.click(continueBtn)

    expect(fetchSpy).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Authorizing…' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled()

    resolveFetch(
      new Response(JSON.stringify({ redirect_url: `${VALID_REDIRECT}?code=once&state=${VALID_STATE}` }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    await waitFor(() =>
      expect(assignSpy).toHaveBeenCalledWith(`${VALID_REDIRECT}?code=once&state=${VALID_STATE}`),
    )
    expect(fetchSpy).toHaveBeenCalledTimes(1)
  })
})
