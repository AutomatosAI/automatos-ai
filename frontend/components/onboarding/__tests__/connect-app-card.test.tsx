/**
 * PRD-222 US-019 — the inline Composio connect card.
 *
 * Reuses the EXISTING OAuth flow (`useInitiateConnection` → the same
 * /api/composio/connect/{app} route + hosted popup the Tools page uses), then
 * bridges the `/tools/callback` page's existing `COMPOSIO_CONNECTED` postMessage
 * back into the card — no new event bus. These tests mock the popup + the
 * connection hooks and drive the callback contract to prove the result reflects
 * into chat state (connected / couldn't-connect), and that no new endpoint is
 * invented (the initiation hook is the only network call).
 */
import { describe, it, expect, vi, beforeEach, afterEach, type MockInstance } from 'vitest'
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react'

const { initiateMock, refetchMock, useConnectedAppsMock } = vi.hoisted(() => ({
  initiateMock: vi.fn(),
  refetchMock: vi.fn(async () => ({ data: [] as any[] })),
  useConnectedAppsMock: vi.fn(),
}))

vi.mock('@/hooks/use-composio-api', () => ({
  useInitiateConnection: () => ({ mutateAsync: initiateMock }),
  useConnectedApps: () => useConnectedAppsMock(),
}))
// PRD-286 W4: who may connect, as the Tools page reads it (an owner unless a case says otherwise).
const ws = vi.hoisted(() => ({ role: 'owner', loading: false }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: ws.loading ? null : { role: ws.role }, isLoading: ws.loading }),
}))

import { ASK_TO_CONNECT } from '@/components/tools/copy'
import { ConnectAppCard } from '../connect-app-card'

/** The list as useConnectedApps answers once it has loaded: its rows, no error. */
function setConnections(rows: Array<{ app_name: string; status: string }>) {
  useConnectedAppsMock.mockReturnValue({ data: rows, isError: false, isInitialLoading: false, refetch: refetchMock })
}

/** The list before it has answered: no data and no error. `isInitialLoading` is true while it fetches and false while
 * the query waits on sign-in (disabled): the card reads neither, so both hold Connect back. */
function setListUnanswered(isInitialLoading: boolean) {
  useConnectedAppsMock.mockReturnValue({ data: undefined, isError: false, isInitialLoading, refetch: refetchMock })
}

/** Dispatch the callback page's COMPOSIO_CONNECTED message (same-origin). */
function postComposioMessage(payload: Record<string, unknown>) {
  act(() => {
    window.dispatchEvent(
      new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', ...payload },
        origin: window.location.origin,
      }),
    )
  })
}

describe('ConnectAppCard (US-019)', () => {
  let openSpy: MockInstance<typeof window.open>
  let popup: { closed: boolean; close: ReturnType<typeof vi.fn>; location: { href: string } }

  beforeEach(() => {
    initiateMock.mockReset()
    refetchMock.mockReset()
    refetchMock.mockResolvedValue({ data: [] })
    useConnectedAppsMock.mockReset()
    setConnections([])
    ws.role = 'owner'
    ws.loading = false
    // jsdom's window.open is a no-op; return a fake, still-open popup.
    popup = { closed: false, close: vi.fn(() => { popup.closed = true }), location: { href: 'about:blank' } }
    openSpy = vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
  })
  afterEach(() => vi.restoreAllMocks())

  it('names the app Auto asked for and offers to connect it', () => {
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)
    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-app', 'GMAIL')
    expect(screen.getByTestId('connect-app-button')).toHaveTextContent(/connect gmail/i)
  })

  it('opens the popup on click (blank-first) then redirects it via the EXISTING OAuth route', async () => {
    initiateMock.mockResolvedValueOnce({ redirect_url: 'https://oauth.example/authorize', app_name: 'GMAIL' })
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    fireEvent.click(screen.getByTestId('connect-app-button'))

    expect(openSpy).toHaveBeenCalledWith(
      'about:blank',
      expect.stringContaining('Connect Gmail'),
      expect.stringContaining('width='),
    )
    await waitFor(() =>
      expect(initiateMock).toHaveBeenCalledWith({
        appName: 'GMAIL',
        callbackUrl: `${window.location.origin}/tools/callback?connected=GMAIL`,
      }),
    )
    await waitFor(() => expect(popup.location.href).toBe('https://oauth.example/authorize'))
    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connecting')
  })

  it('says Allow pop-ups for this site when the browser blocks the sign-in window (PRD-318 US-202.1)', async () => {
    openSpy.mockReturnValueOnce(null)
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    fireEvent.click(screen.getByTestId('connect-app-button'))

    await waitFor(() =>
      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'failed'),
    )
    expect(screen.getByTestId('connect-app-error')).toHaveTextContent(/Allow pop-ups for this site/i)
    expect(initiateMock).not.toHaveBeenCalled()
  })

  it('reflects a successful callback back into the card', async () => {
    initiateMock.mockResolvedValueOnce({ redirect_url: 'https://oauth.example/authorize', app_name: 'GMAIL' })
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    fireEvent.click(screen.getByTestId('connect-app-button'))
    await waitFor(() =>
      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connecting'),
    )

    // The /tools/callback page posts this on success.
    postComposioMessage({ app: 'GMAIL', status: 'active', connected: true })

    await waitFor(() =>
      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected'),
    )
    expect(screen.getByTestId('connect-app-done')).toHaveTextContent(/gmail is connected/i)
    expect(refetchMock).toHaveBeenCalled()
  })

  it('reflects a failed callback as a retryable error', async () => {
    initiateMock.mockResolvedValueOnce({ redirect_url: 'https://oauth.example/authorize', app_name: 'GMAIL' })
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    fireEvent.click(screen.getByTestId('connect-app-button'))
    await waitFor(() =>
      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connecting'),
    )

    postComposioMessage({ app: 'GMAIL', status: 'failed', connected: false })

    await waitFor(() =>
      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'failed'),
    )
    expect(screen.getByTestId('connect-app-error')).toBeInTheDocument()
    // still retryable
    expect(screen.getByTestId('connect-app-button')).toBeInTheDocument()
  })

  it('ignores a callback for a different app', async () => {
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)
    postComposioMessage({ app: 'SLACK', status: 'active', connected: true })
    // never entered connecting, never flipped to connected
    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'idle')
  })

  it('notices its own app connected elsewhere (another card, the Tools page), only from this origin', async () => {
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: true },
        origin: 'https://evil.example',
      }))
    })
    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'idle')

    postComposioMessage({ app: 'gmail', connected: true })

    await waitFor(() => expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected'))
    expect(refetchMock).toHaveBeenCalled()
    expect(initiateMock).not.toHaveBeenCalled()
  })

  it('NO_AUTH apps (empty redirect_url) close the blank window and connect', async () => {
    initiateMock.mockResolvedValueOnce({ redirect_url: '', app_name: 'COMPOSIO_SEARCH' })
    render(<ConnectAppCard appName="COMPOSIO_SEARCH" displayName="Search" />)

    fireEvent.click(screen.getByTestId('connect-app-button'))

    await waitFor(() =>
      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected'),
    )
    expect(popup.close).toHaveBeenCalled()
  })

  it('an app the backend answers already connected (empty redirect_url) refetches and closes the blank window', async () => {
    initiateMock.mockResolvedValueOnce({ redirect_url: '', app_name: 'GMAIL' })
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    fireEvent.click(screen.getByTestId('connect-app-button'))

    await waitFor(() =>
      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected'),
    )
    expect(refetchMock).toHaveBeenCalled()
    expect(popup.close).toHaveBeenCalled()
  })

  it('renders as connected when the app is already active in the list', () => {
    setConnections([{ app_name: 'GMAIL', status: 'active' }])
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)
    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected')
    expect(screen.queryByTestId('connect-app-button')).toBeNull()
  })

  it('fires onConnected exactly once', async () => {
    const onConnected = vi.fn()
    initiateMock.mockResolvedValueOnce({ redirect_url: 'https://oauth.example/authorize', app_name: 'GMAIL' })
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" onConnected={onConnected} />)

    fireEvent.click(screen.getByTestId('connect-app-button'))
    await waitFor(() =>
      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connecting'),
    )
    postComposioMessage({ app: 'GMAIL', status: 'active', connected: true })
    postComposioMessage({ app: 'GMAIL', status: 'active', connected: true })

    await waitFor(() => expect(onConnected).toHaveBeenCalledWith('GMAIL'))
    expect(onConnected).toHaveBeenCalledTimes(1)
  })

  describe('who may connect (PRD-286 W4, the Tools page\'s permission)', () => {
    it('an editor reads who can connect, and gets no button: the connect route would refuse them', () => {
      ws.role = 'editor'
      render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

      expect(screen.queryByTestId('connect-app-button')).toBeNull()
      expect(screen.getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
      expect(screen.getByTestId('connect-app-card')).not.toHaveTextContent(/connect it right here/i)
    })

    it('while the role is not known, neither the button nor the ask line shows', () => {
      ws.loading = true
      render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

      expect(screen.queryByTestId('connect-app-button')).toBeNull()
      expect(screen.queryByTestId('ask-to-connect')).toBeNull()
      expect(screen.getByTestId('connect-pending')).toBeInTheDocument()
    })

    it('an owner or admin gets the button', () => {
      ws.role = 'admin'
      render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

      expect(screen.getByTestId('connect-app-button')).toHaveTextContent(/connect gmail/i)
      expect(screen.queryByTestId('ask-to-connect')).toBeNull()
    })

    it('an editor still sees an app connected already as connected', () => {
      ws.role = 'editor'
      setConnections([{ app_name: 'GMAIL', status: 'active' }])
      render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

      expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected')
      expect(screen.queryByTestId('ask-to-connect')).toBeNull()
    })
  })

  describe('an app whose sign-in expired (PRD-286 W5)', () => {
    it('says the sign-in expired and offers Reconnect, through the same OAuth route', async () => {
      initiateMock.mockResolvedValueOnce({ redirect_url: 'https://oauth.example/authorize', app_name: 'GMAIL' })
      setConnections([{ app_name: 'GMAIL', status: 'expired' }])
      render(<ConnectAppCard appName="GMAIL" displayName="Gmail" expired />)

      const card = screen.getByTestId('connect-app-card')
      expect(card).toHaveTextContent('Reconnect Gmail')
      expect(card).toHaveTextContent(
        'The sign-in to Gmail has expired. Reconnect it right here — it opens a secure sign-in and comes straight back.',
      )
      expect(card).not.toHaveTextContent(/Auto needs Gmail/)
      expect(screen.getByTestId('connect-app-button')).toHaveTextContent('Reconnect Gmail')

      fireEvent.click(screen.getByTestId('connect-app-button'))
      await waitFor(() =>
        expect(initiateMock).toHaveBeenCalledWith({
          appName: 'GMAIL',
          callbackUrl: `${window.location.origin}/tools/callback?connected=GMAIL`,
        }),
      )
    })

    it('an editor reads that the sign-in expired and who can connect, with no button', () => {
      ws.role = 'editor'
      render(<ConnectAppCard appName="GMAIL" displayName="Gmail" expired />)

      const card = screen.getByTestId('connect-app-card')
      expect(card).toHaveTextContent('The sign-in to Gmail has expired.')
      expect(card).not.toHaveTextContent(/right here/i)
      expect(screen.queryByTestId('connect-app-button')).toBeNull()
      expect(screen.getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
    })

    it('without the flag, the card reads as before', () => {
      render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

      expect(screen.getByTestId('connect-app-card')).toHaveTextContent('Auto needs Gmail for this.')
      expect(screen.getByTestId('connect-app-button')).not.toHaveTextContent(/Reconnect/)
    })
  })

  it('offers no Connect until the connection list has answered, so a connected app never offers it first', () => {
    setListUnanswered(true)
    const { rerender } = render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    expect(screen.queryByTestId('connect-app-button')).toBeNull()
    expect(screen.getByTestId('connect-pending')).toBeInTheDocument()

    setConnections([{ app_name: 'GMAIL', status: 'active' }])
    rerender(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)
    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected')
    expect(screen.queryByTestId('connect-app-button')).toBeNull()
  })

  it('offers no Connect while the list waits on sign-in (a disabled query: not loading, no data)', () => {
    setListUnanswered(false)
    const { rerender } = render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    expect(screen.queryByTestId('connect-app-button')).toBeNull()
    expect(screen.getByTestId('connect-pending')).toBeInTheDocument()

    setConnections([])
    rerender(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)
    expect(screen.getByTestId('connect-app-button')).toHaveTextContent(/connect gmail/i)
  })

  it('a list that failed does not hold Connect back', () => {
    useConnectedAppsMock.mockReturnValue({ data: undefined, isError: true, isInitialLoading: false, refetch: refetchMock })
    render(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    expect(screen.getByTestId('connect-app-button')).toHaveTextContent(/connect gmail/i)
    expect(screen.queryByTestId('connect-pending')).toBeNull()
  })
})
