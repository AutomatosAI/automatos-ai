/**
 * PRD-286 Wave 2 — the one connect hook (hooks/use-connect-app.ts), in the Tools page's mode
 * (`blank-first`): the sign-in window opens on the click, before the route answers; every connect
 * ends in exactly one outcome. The inline card's mode (`after-answer`) is covered through the card
 * (components/onboarding/__tests__/connect-app-card.test.tsx).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, renderHook } from '@testing-library/react'

const { initiateMock } = vi.hoisted(() => ({ initiateMock: vi.fn() }))
vi.mock('@/hooks/use-composio-api', () => ({ useInitiateConnection: () => ({ mutateAsync: initiateMock }) }))

import { CALLBACK_PATH, useConnectApp } from '../use-connect-app'
import type { ConnectOutcome } from '../use-connect-app'

interface FakeWindow {
  closed: boolean
  close: ReturnType<typeof vi.fn>
  location: { href: string }
}

function fakeWindow(): FakeWindow {
  const popup: FakeWindow = { closed: false, close: vi.fn(), location: { href: 'about:blank' } }
  popup.close.mockImplementation(() => {
    popup.closed = true
  })
  return popup
}

function setup(checkConnected = vi.fn(async () => false)) {
  const onSettled = vi.fn<(app: string, outcome: ConnectOutcome, label: string) => void>()
  const hook = renderHook(() => useConnectApp({ windowMode: 'blank-first', checkConnected, onSettled }))
  return { hook, onSettled, checkConnected }
}

describe('useConnectApp (blank-first, the Tools page)', () => {
  let popup: FakeWindow
  let openSpy: ReturnType<typeof vi.spyOn>

  beforeEach(() => {
    vi.useFakeTimers()
    initiateMock.mockReset()
    popup = fakeWindow()
    openSpy = vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('opens the window on the click, then sends it to the sign-in, with the callback naming the app', async () => {
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    const { hook } = setup()

    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    expect(openSpy).toHaveBeenCalledWith('about:blank', 'Connect Gmail', expect.stringContaining('width=600'))
    expect(initiateMock).toHaveBeenCalledWith({
      appName: 'GMAIL',
      callbackUrl: `${window.location.origin}${CALLBACK_PATH}?connected=GMAIL`,
    })
    expect(popup.location.href).toBe('https://auth.example/gmail')
    expect(hook.result.current.connecting).toBe('GMAIL')
  })

  it('an empty redirect_url is connected now: the window closes and nothing waits', async () => {
    initiateMock.mockResolvedValue({ redirect_url: '' })
    const { hook, onSettled } = setup()

    await act(async () => hook.result.current.connect('COMPOSIO_SEARCH', 'Search'))

    expect(popup.close).toHaveBeenCalled()
    expect(onSettled).toHaveBeenCalledWith('COMPOSIO_SEARCH', { kind: 'connected' }, 'Search')
    expect(hook.result.current.connecting).toBeNull()
  })

  it('a window closed without connecting settles as unfinished once the list says so', async () => {
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    const { hook, onSettled, checkConnected } = setup()
    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    popup.closed = true
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000)
    })

    expect(checkConnected).toHaveBeenCalledWith('GMAIL')
    expect(onSettled).toHaveBeenCalledTimes(1)
    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'unfinished' }, 'Gmail')
    expect(hook.result.current.connecting).toBeNull()
  })

  it('a window closed after connecting (the callback missed) settles as connected', async () => {
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    const { hook, onSettled } = setup(vi.fn(async () => true))
    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    popup.closed = true
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000)
    })

    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'connected' }, 'Gmail')
  })

  it("the callback's message settles it at once, and the close poll then says nothing more", async () => {
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    const { hook, onSettled, checkConnected } = setup()
    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: true },
        origin: window.location.origin,
      }))
    })
    popup.closed = true
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000)
    })

    expect(onSettled).toHaveBeenCalledTimes(1)
    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'connected' }, 'Gmail')
    expect(checkConnected).not.toHaveBeenCalled()
  })

  it('a message for another app, or from another origin, is ignored', async () => {
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    const { hook, onSettled } = setup()
    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    act(() => {
      window.dispatchEvent(new MessageEvent('message', { data: { type: 'COMPOSIO_CONNECTED', app: 'SLACK' }, origin: window.location.origin }))
      window.dispatchEvent(new MessageEvent('message', { data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL' }, origin: 'https://evil.example' }))
    })

    expect(onSettled).not.toHaveBeenCalled()
    expect(hook.result.current.connecting).toBe('GMAIL')
  })

  it("a refused connect closes the window and hands on the server's words", async () => {
    initiateMock.mockRejectedValue(new Error('Connecting Gmail needs an owner or admin.'))
    const { hook, onSettled } = setup()

    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    expect(popup.close).toHaveBeenCalled()
    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'failed', message: 'Connecting Gmail needs an owner or admin.' }, 'Gmail')
  })

  it('after ten minutes with the window still open it settles as slow, still accepts a late callback or focus, and Connect works again', async () => {
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    const { hook, onSettled, checkConnected } = setup()
    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    // Five minutes is no longer a timeout — the sign-in link stays live for 10 minutes.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5 * 60 * 1000)
    })
    expect(onSettled).not.toHaveBeenCalled()
    expect(hook.result.current.connecting).toBe('GMAIL')

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5 * 60 * 1000)
    })

    expect(popup.closed).toBe(false)
    expect(checkConnected).toHaveBeenCalledWith('GMAIL')
    expect(onSettled).toHaveBeenCalledTimes(1)
    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'slow' }, 'Gmail')
    expect(hook.result.current.connecting).toBeNull()

    // A late callback message after `slow` is still accepted once.
    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'GMAIL', connected: true },
        origin: window.location.origin,
      }))
    })
    expect(onSettled).toHaveBeenCalledTimes(2)
    expect(onSettled).toHaveBeenLastCalledWith('GMAIL', { kind: 'connected' }, 'Gmail')

    await act(async () => hook.result.current.connect('SLACK', 'Slack'))
    expect(initiateMock).toHaveBeenCalledTimes(2)
    expect(hook.result.current.connecting).toBe('SLACK')
  })

  it('re-checks on window focus both while waiting and after settling as slow, and accepts a late refusal', async () => {
    let connected = false
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    const check = vi.fn(async () => connected)
    const { hook, onSettled } = setup(check)

    // 1. Focus while waiting (pending) settles as connected once checkConnected answers true.
    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))
    connected = true
    await act(async () => {
      window.dispatchEvent(new Event('focus'))
      await Promise.resolve()
    })
    expect(onSettled).toHaveBeenCalledTimes(1)
    expect(onSettled).toHaveBeenLastCalledWith('GMAIL', { kind: 'connected' }, 'Gmail')

    // 2. Focus after settling as slow accepts late completion.
    connected = false
    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10 * 60 * 1000)
    })
    expect(onSettled).toHaveBeenLastCalledWith('GMAIL', { kind: 'slow' }, 'Gmail')
    expect(hook.result.current.waitingLate).toBe(true)

    connected = true
    await act(async () => {
      window.dispatchEvent(new Event('focus'))
      await Promise.resolve()
    })
    expect(onSettled).toHaveBeenLastCalledWith('GMAIL', { kind: 'connected' }, 'Gmail')
    expect(hook.result.current.waitingLate).toBe(false)

    // 3. Late refusal (connected: false) after slow settles as ended and clears waitingLate.
    connected = false
    await act(async () => hook.result.current.connect('SLACK', 'Slack'))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10 * 60 * 1000)
    })
    expect(hook.result.current.waitingLate).toBe(true)
    act(() => {
      window.dispatchEvent(new MessageEvent('message', {
        data: { type: 'COMPOSIO_CONNECTED', app: 'SLACK', connected: false },
        origin: window.location.origin,
      }))
    })
    expect(onSettled).toHaveBeenLastCalledWith('SLACK', { kind: 'ended' }, 'Slack')
    expect(hook.result.current.waitingLate).toBe(false)
  })

  it('opens no sign-in once the component is gone, and closes the blank window it opened', async () => {
    let answer: (value: { redirect_url: string }) => void = () => undefined
    initiateMock.mockReturnValue(new Promise((resolve) => {
      answer = resolve
    }))
    const { hook, onSettled } = setup()
    act(() => {
      void hook.result.current.connect('GMAIL', 'Gmail')
    })
    expect(openSpy).toHaveBeenCalledTimes(1)

    hook.unmount()
    await act(async () => answer({ redirect_url: 'https://auth.example/gmail' }))

    expect(popup.close).toHaveBeenCalled()
    expect(popup.location.href).toBe('about:blank')
    expect(openSpy).toHaveBeenCalledTimes(1)
    expect(onSettled).not.toHaveBeenCalled()
  })

  it('after-answer mode (the chat card) opens nothing when the answer comes after the component is gone', async () => {
    let answer: (value: { redirect_url: string }) => void = () => undefined
    initiateMock.mockReturnValue(new Promise((resolve) => {
      answer = resolve
    }))
    const onSettled = vi.fn()
    const hook = renderHook(() => useConnectApp({ windowMode: 'after-answer', checkConnected: vi.fn(async () => false), onSettled }))
    act(() => {
      void hook.result.current.connect('GMAIL', 'Gmail')
    })

    hook.unmount()
    await act(async () => answer({ redirect_url: 'https://auth.example/gmail' }))

    expect(openSpy).not.toHaveBeenCalled()
    expect(onSettled).not.toHaveBeenCalled()
  })

  it('connects one app at a time', async () => {
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    const { hook } = setup()
    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    await act(async () => hook.result.current.connect('SLACK', 'Slack'))

    expect(initiateMock).toHaveBeenCalledTimes(1)
    expect(hook.result.current.connecting).toBe('GMAIL')
  })
})

/** PRD-286 Wave 3 — a blocked sign-in window: the Tools page goes to the sign-in in this tab
 * (`go-there`, the default); the agent Tools tab says so instead (`say-so`), keeping its form. */
describe('useConnectApp when the browser blocks the sign-in window', () => {
  const PAGE = 'http://localhost:3000/agents'

  beforeEach(() => {
    initiateMock.mockReset()
    initiateMock.mockResolvedValue({ redirect_url: 'https://auth.example/gmail' })
    vi.stubGlobal('location', { ...window.location, href: PAGE })
    vi.spyOn(window, 'open').mockReturnValue(null)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  function setupBlocked(windowMode: 'blank-first' | 'after-answer', whenBlocked?: 'go-there' | 'say-so') {
    const onSettled = vi.fn<(app: string, outcome: ConnectOutcome, label: string) => void>()
    const hook = renderHook(() => useConnectApp({ windowMode, whenBlocked, checkConnected: vi.fn(async () => false), onSettled }))
    return { hook, onSettled }
  }

  it('say-so (blank-first): settles as blocked, starts no sign-in on the server and never navigates', async () => {
    const { hook, onSettled } = setupBlocked('blank-first', 'say-so')

    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'blocked' }, 'Gmail')
    expect(initiateMock).not.toHaveBeenCalled()
    expect(window.location.href).toBe(PAGE)
    expect(hook.result.current.connecting).toBeNull()
  })

  it('say-so (blank-first): a blank window closed while the route answers settles as blocked, without navigating', async () => {
    const blank = fakeWindow()
    vi.spyOn(window, 'open').mockReturnValue(blank as unknown as Window)
    initiateMock.mockImplementation(async () => {
      blank.closed = true
      return { redirect_url: 'https://auth.example/gmail' }
    })
    const { hook, onSettled } = setupBlocked('blank-first', 'say-so')

    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'blocked' }, 'Gmail')
    expect(window.location.href).toBe(PAGE)
    expect(hook.result.current.connecting).toBeNull()
  })

  it('say-so (after-answer): settles as blocked and never navigates', async () => {
    const { hook, onSettled } = setupBlocked('after-answer', 'say-so')

    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'blocked' }, 'Gmail')
    expect(window.location.href).toBe(PAGE)
  })

  it('the default (go-there, the Tools page) still sends this tab to the sign-in', async () => {
    const { hook, onSettled } = setupBlocked('blank-first')

    await act(async () => hook.result.current.connect('GMAIL', 'Gmail'))

    expect(window.location.href).toBe('https://auth.example/gmail')
    expect(onSettled).toHaveBeenCalledWith('GMAIL', { kind: 'redirected' }, 'Gmail')
  })
})
