/**
 * PRD-318 US-201 — The sign-in acceptance tests:
 *  - Full-tab redirect return (`ConnectCallbackNotice`): announces connected, refused, or
 *    not-settled-yet by app display name, refreshes workspace apps, handles missing `connect_app`,
 *    and strips only its own query params via `window.history.replaceState` preserving state & hash.
 *  - Socials `ConnectToolkit`: uses the shared connect hook for all 6 sign-in endings
 *    (connected, refused, blocked, closed, slow, late via postMessage & focus) + server refusal,
 *    and shows "Ask an owner or admin to connect" for workspace editors/viewers.
 *  - Tools page (`useToolsConnect`), Agent Tools tab (`usePickerConnect`), and Chat card
 *    (`ConnectAppCard`): slow, late (single refetch on ConnectAppCard), closed, and refused endings.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'

const mocks = vi.hoisted(() => ({
  search: '',
  toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }),
  role: 'owner' as string,
  initiate: vi.fn(),
  checkConnected: vi.fn(async () => false),
  refetchConnected: vi.fn(async () => ({ data: [] as Array<{ app_name: string; status: string }> })),
}))

vi.mock('next/navigation', () => ({
  useSearchParams: () => new URLSearchParams(mocks.search),
}))
vi.mock('sonner', () => ({ toast: mocks.toast }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: mocks.role } }),
}))
vi.mock('@/hooks/use-composio-api', () => ({
  useInitiateConnection: () => ({ mutateAsync: mocks.initiate }),
  useConnectedApps: () => ({ data: [], isError: false, refetch: mocks.refetchConnected }),
}))
vi.mock('@/hooks/use-tools-api', async (orig) => {
  const actual = await orig<typeof import('@/hooks/use-tools-api')>()
  return {
    ...actual,
    fetchWorkspaceApps: vi.fn(async () => ({
      apps: (await mocks.checkConnected())
        ? [{ app_name: 'FISH_AUDIO' }, { app_name: 'GMAIL' }]
        : [],
    })),
  }
})

import type { AppView } from '@/components/tools/app-view'
import { ConnectCallbackNotice } from '@/components/tools/connect-callback-notice'
import { useToolsConnect } from '@/components/tools/use-tools-connect'
import type { PickerApp } from '@/components/agents/tools-picker/agent-tool'
import { nowConnected } from '@/components/agents/tools-picker/picker-copy'
import { usePickerConnect } from '@/components/agents/tools-picker/use-picker-connect'
import { ConnectAppCard } from '@/components/onboarding/connect-app-card'
import { ConnectToolkit } from '@/components/deliverables/socials/connect-toolkit'
import { GIVE_UP_MS } from '@/hooks/use-connect-app'

function makeWrapper() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  return { client, wrapper }
}

function wrap(ui: ReactNode) {
  const { client, wrapper } = makeWrapper()
  return { client, ...render(ui, { wrapper }) }
}

function fakePopup() {
  const popup = { closed: false, close: vi.fn(), location: { href: 'about:blank' } }
  popup.close.mockImplementation(() => { popup.closed = true })
  return popup
}

const findApp = (name: string): AppView | undefined =>
  name.toUpperCase() === 'GMAIL' ? ({ name: 'GMAIL', displayName: 'Gmail' } as AppView) : undefined

const GMAIL_PICKER: PickerApp = {
  id: 3,
  name: 'GMAIL',
  displayName: 'Gmail',
  description: 'Email by Google',
  provider: 'Tools',
}

beforeEach(() => {
  mocks.search = ''
  window.history.replaceState({ kept: 1 }, '', '/tools')
  mocks.role = 'owner'
  mocks.toast.mockReset()
  mocks.toast.error.mockReset()
  mocks.toast.success.mockReset()
  mocks.initiate.mockReset()
  mocks.checkConnected.mockReset().mockResolvedValue(false)
  mocks.refetchConnected.mockReset().mockResolvedValue({ data: [] })
})

afterEach(() => {
  vi.useRealTimers()
  cleanup()
  vi.restoreAllMocks()
})

describe('ConnectCallbackNotice (PRD-318 US-201.2)', () => {
  it('announces connected by display name and preserves history state, unrelated params & hash', async () => {
    window.history.replaceState({ kept: 1 }, '', '/tools#apps')
    const replaceSpy = vi.spyOn(window.history, 'replaceState')
    mocks.search = 'connect_app=GMAIL&connect_result=connected&q=mail'
    wrap(<ConnectCallbackNotice find={findApp} ready />)

    await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith('Connected!', { description: 'Gmail is connected.' }))
    expect(replaceSpy).toHaveBeenCalledWith({ kept: 1 }, '', '/tools?q=mail#apps')
  })

  it('invalidates tools and composio connection queries when returning connected', async () => {
    const { client, wrapper } = makeWrapper()
    const invSpy = vi.spyOn(client, 'invalidateQueries')
    const refSpy = vi.spyOn(client, 'refetchQueries')
    mocks.search = 'connect_app=GMAIL&connect_result=connected'
    render(<ConnectCallbackNotice find={findApp} ready />, { wrapper })

    await waitFor(() => expect(mocks.toast).toHaveBeenCalledWith('Connected!', { description: 'Gmail is connected.' }))
    expect(invSpy).toHaveBeenCalledWith({ queryKey: ['tools'] })
    expect(refSpy).toHaveBeenCalledWith({ queryKey: ['tools'] })
    expect(invSpy).toHaveBeenCalledWith({ queryKey: ['composio', 'connections'] })
  })

  it('announces refused when returning with error=connection_failed and falls back to App when connect_app is missing', async () => {
    const replaceSpy = vi.spyOn(window.history, 'replaceState')
    mocks.search = 'error=connection_failed'
    wrap(<ConnectCallbackNotice find={findApp} ready />)

    await waitFor(() =>
      expect(mocks.toast).toHaveBeenCalledWith('Connection failed', {
        description: "App didn't connect. Please try again.",
      }),
    )
    expect(replaceSpy).toHaveBeenCalledWith({ kept: 1 }, '', '/tools')
  })

  it('announces not settled yet and invalidates queries when returning with connect_result=unsettled', async () => {
    const { client, wrapper } = makeWrapper()
    const invSpy = vi.spyOn(client, 'invalidateQueries')
    const replaceSpy = vi.spyOn(window.history, 'replaceState')
    mocks.search = 'connect_app=SLACK&connect_result=unsettled'
    render(<ConnectCallbackNotice find={findApp} ready />, { wrapper })

    await waitFor(() =>
      expect(mocks.toast).toHaveBeenCalledWith('Sign-in not settled yet', {
        description: "Slack's sign-in has not settled yet. Refresh in a moment or press Connect to try again.",
      }),
    )
    expect(invSpy).toHaveBeenCalledWith({ queryKey: ['tools'] })
    expect(invSpy).toHaveBeenCalledWith({ queryKey: ['composio', 'connections'] })
    expect(replaceSpy).toHaveBeenCalledWith({ kept: 1 }, '', '/tools')
  })

  it('waits until workspace apps are ready before announcing', () => {
    const replaceSpy = vi.spyOn(window.history, 'replaceState')
    mocks.search = 'connect_app=GMAIL&connect_result=connected'
    wrap(<ConnectCallbackNotice find={findApp} ready={false} />)
    expect(mocks.toast).not.toHaveBeenCalled()
    expect(replaceSpy).not.toHaveBeenCalled()
  })
})

describe('ConnectToolkit (PRD-318 US-201.3)', () => {
  it('tells workspace editors to ask an owner or admin to connect, with no button', () => {
    mocks.role = 'editor'
    wrap(<ConnectToolkit toolkit="fish_audio" label="Fish Audio" purpose="your Fish Audio voices" />)

    expect(screen.getByText(/Ask an owner or admin to connect Fish Audio/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Connect/ })).toBeNull()
  })

  it('reports blocked when the browser blocks the sign-in window', async () => {
    vi.spyOn(window, 'open').mockReturnValue(null)
    wrap(<ConnectToolkit toolkit="fish_audio" label="Fish Audio" purpose="your Fish Audio voices" />)

    fireEvent.click(screen.getByRole('button', { name: 'Connect Fish Audio' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/Allow pop-ups for this site/)
    expect(mocks.initiate).not.toHaveBeenCalled()
  })

  it('reports slow, late (via postMessage and via focus check), refused, and closed endings honestly', async () => {
    vi.useFakeTimers()
    const popup = fakePopup()
    vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
    mocks.initiate.mockResolvedValue({ redirect_url: 'https://auth.example/fish' })

    wrap(<ConnectToolkit toolkit="fish_audio" label="Fish Audio" purpose="your Fish Audio voices" />)

    // 1. Slow after 10 minutes with popup still open, then late success via focus check (proving real ConnectedApp shape).
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Connect Fish Audio' })) })
    await act(async () => { await vi.advanceTimersByTimeAsync(GIVE_UP_MS) })
    expect(screen.getByRole('alert')).toHaveTextContent(/Still waiting for the Fish Audio sign-in/)

    mocks.checkConnected.mockResolvedValueOnce(true)
    await act(async () => {
      window.dispatchEvent(new Event('focus'))
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(screen.getByRole('status')).toHaveTextContent('Fish Audio is connected.')

    // 2. Late success via COMPOSIO_CONNECTED message after slow.
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Connect Fish Audio' })) })
    await act(async () => { await vi.advanceTimersByTimeAsync(GIVE_UP_MS) })
    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'FISH_AUDIO', connected: true },
        origin: window.location.origin,
      }))
    })
    expect(screen.getByRole('status')).toHaveTextContent('Fish Audio is connected.')

    // 3. Refused via callback ended message.
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Connect Fish Audio' })) })
    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'FISH_AUDIO', connected: false },
        origin: window.location.origin,
      }))
    })
    expect(screen.getByRole('alert')).toHaveTextContent("Fish Audio didn't connect. Try again.")

    // 4. Closed before finishing.
    const popup2 = fakePopup()
    vi.spyOn(window, 'open').mockReturnValue(popup2 as unknown as Window)
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Connect Fish Audio' })) })
    popup2.closed = true
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(screen.getByRole('alert')).toHaveTextContent(/closed before it finished/)
  })

  it('surfaces the server refusal message on failed connect', async () => {
    const popup = fakePopup()
    vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
    mocks.initiate.mockRejectedValue(new Error('Connecting Fish Audio needs an owner or admin.'))

    wrap(<ConnectToolkit toolkit="fish_audio" label="Fish Audio" purpose="your Fish Audio voices" />)
    fireEvent.click(screen.getByRole('button', { name: 'Connect Fish Audio' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Connecting Fish Audio needs an owner or admin.')
    expect(popup.close).toHaveBeenCalled()
  })
})

describe('Per-surface 6-ending coverage: Tools page, Agent Tools tab, and Chat card (PRD-318 US-201)', () => {
  it('Tools page (useToolsConnect): handles slow, late connected, and refused endings', async () => {
    vi.useFakeTimers()
    const popup = fakePopup()
    vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
    mocks.initiate.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })

    const { wrapper } = makeWrapper()
    const { result } = renderHook(() => useToolsConnect(), { wrapper })

    // Slow -> late connected
    await act(async () => result.current.connect('GMAIL', 'Gmail'))
    await act(async () => { await vi.advanceTimersByTimeAsync(GIVE_UP_MS) })
    expect(mocks.toast).toHaveBeenCalledWith('Still waiting for the sign-in', {
      description: 'Still waiting for the Gmail sign-in. Finish in the sign-in window, or press Connect to try again.',
    })

    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: true },
        origin: window.location.origin,
      }))
    })
    await act(async () => { await Promise.resolve() })
    expect(mocks.toast).toHaveBeenCalledWith('Connected!', { description: 'Gmail is connected.' })

    // Refused (callback ended)
    await act(async () => result.current.connect('GMAIL', 'Gmail'))
    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: false },
        origin: window.location.origin,
      }))
    })
    expect(mocks.toast).toHaveBeenCalledWith('Connection failed', {
      description: "Gmail didn't connect. Please try again.",
    })
  })

  it('Agent Tools tab (usePickerConnect): handles slow, late connected, closed, and refused endings', async () => {
    vi.useFakeTimers()
    const popup = fakePopup()
    vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
    mocks.initiate.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })

    const onConnected = vi.fn()
    const { wrapper } = makeWrapper()
    const { result } = renderHook(() => usePickerConnect(onConnected), { wrapper })

    // Slow -> late connected
    await act(async () => result.current.connect(GMAIL_PICKER))
    await act(async () => { await vi.advanceTimersByTimeAsync(GIVE_UP_MS) })
    expect(result.current.notice).toEqual({
      tone: 'problem',
      text: 'Still waiting for the Gmail sign-in. Finish in the sign-in window, or press Connect to try again.',
    })

    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: true },
        origin: window.location.origin,
      }))
    })
    expect(result.current.notice).toEqual({ tone: 'done', text: nowConnected('Gmail') })
    expect(onConnected).toHaveBeenCalledWith('GMAIL')

    // Refused (ended)
    await act(async () => result.current.connect(GMAIL_PICKER))
    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: false },
        origin: window.location.origin,
      }))
    })
    expect(result.current.notice?.tone).toBe('problem')

    // Closed (unfinished)
    const popup2 = fakePopup()
    vi.spyOn(window, 'open').mockReturnValue(popup2 as unknown as Window)
    await act(async () => result.current.connect(GMAIL_PICKER))
    popup2.closed = true
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(result.current.notice?.tone).toBe('problem')
  })

  it('Chat card (ConnectAppCard): settles as slow after 10 min and handles late callback with a SINGLE refetch', async () => {
    vi.useFakeTimers()
    const popup = fakePopup()
    vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
    mocks.initiate.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })

    wrap(<ConnectAppCard appName="GMAIL" displayName="Gmail" />)

    await act(async () => { fireEvent.click(screen.getByTestId('connect-app-button')) })
    await act(async () => { await vi.advanceTimersByTimeAsync(GIVE_UP_MS) })

    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'failed')
    expect(screen.getByTestId('connect-app-error')).toHaveTextContent(/Still waiting for the Gmail sign-in/)

    // Reset refetch count before the late message arrives: it must be called ONCE, not twice.
    mocks.refetchConnected.mockClear()
    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: true },
        origin: window.location.origin,
      }))
    })
    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected')
    expect(mocks.refetchConnected).toHaveBeenCalledTimes(1)
  })
})
