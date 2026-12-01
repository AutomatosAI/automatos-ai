'use client'

/**
 * PRD-286 Wave 2 — the one way the web app connects an app. The Tools page's cards and details
 * popup and the inline connect card in chat (components/onboarding/connect-app-card.tsx) all use it.
 *
 * Taken from that card (PRD-222 US-019): `POST /api/composio/connect/{app}` (useInitiateConnection),
 * then the provider's sign-in in a window. The callback page (app/tools/callback/page.tsx) settles
 * the sign-in with the backend and posts `COMPOSIO_CONNECTED` to this window; a poll notices the
 * window closing and asks whether the app is connected now. An empty `redirect_url` in the answer
 * means connected now (an app with no sign-in, or one Composio still holds a live account for):
 * no window opens.
 *
 * Every connect ends in exactly one outcome, handed to `onSettled`; the caller says it its way.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { MutableRefObject } from 'react'

import { isComposioConnectSuccess } from '@/components/tools/composio-connection-message'
import type { ComposioConnectedMessage } from '@/components/tools/composio-connection-message'
import { useInitiateConnection } from '@/hooks/use-composio-api'

export const CONNECTED_MESSAGE = 'COMPOSIO_CONNECTED'
export const CALLBACK_PATH = '/tools/callback'
const WINDOW_WIDTH = 600
const WINDOW_HEIGHT = 700
const CLOSED_POLL_MS = 1000
/** A window still open after this long is treated as closed: the connect settles (connected, or
 * the sign-in did not finish), so no timer outlives a forgotten sign-in and Connect works again. */
const GIVE_UP_MS = 5 * 60 * 1000
const BLANK_PAGE = 'about:blank'
const START_FAILED = 'The connection could not start. Try again.'

export type ConnectOutcome =
  /** Connected: the callback said so, the route answered with no sign-in, or the list says so after the window closed. */
  | { readonly kind: 'connected' }
  /** The callback said the sign-in ended without connecting. */
  | { readonly kind: 'ended' }
  /** The window closed and the app is still not connected. */
  | { readonly kind: 'unfinished' }
  /** The browser blocked the window, so this page went to the sign-in itself. */
  | { readonly kind: 'redirected' }
  /** The browser blocked the window and the caller said never to leave the page (`whenBlocked: 'say-so'`). */
  | { readonly kind: 'blocked' }
  /** The connect route refused or failed; `message` is the server's words for the person. */
  | { readonly kind: 'failed'; readonly message: string }

const CONNECTED: ConnectOutcome = { kind: 'connected' }
const ENDED: ConnectOutcome = { kind: 'ended' }
const UNFINISHED: ConnectOutcome = { kind: 'unfinished' }
const REDIRECTED: ConnectOutcome = { kind: 'redirected' }
const BLOCKED: ConnectOutcome = { kind: 'blocked' }

/**
 * How the sign-in window opens. `blank-first` opens an empty window on the click itself, so no
 * pop-up blocker stops it, and goes to the sign-in in this window when it was blocked anyway (the
 * Tools page). `after-answer` opens the sign-in once the route answers (the inline card).
 */
export type WindowMode = 'blank-first' | 'after-answer'

/**
 * What a blocked sign-in window does. `go-there` (the default) sends this page to the sign-in in
 * `blank-first` mode. `say-so` never leaves the page (a form there may be unsaved: the agent Tools
 * tab) and settles the connect as `blocked`, so the caller can ask for pop-ups to be allowed.
 */
export type WhenBlocked = 'go-there' | 'say-so'

export interface ConnectAppOptions {
  readonly windowMode: WindowMode
  readonly whenBlocked?: WhenBlocked
  /** Whether the app is connected now; asked once the window closes. */
  readonly checkConnected: (app: string) => Promise<boolean>
  readonly onSettled: (app: string, outcome: ConnectOutcome, label: string) => void
}

export interface ConnectAppControl {
  /** The app whose connect is under way, or null. */
  readonly connecting: string | null
  /** Connects `app` (its name, e.g. GMAIL); `label` names it to the person. One at a time. */
  readonly connect: (app: string, label: string) => void
}

interface Pending {
  readonly app: string
  readonly label: string
  readonly stop: () => void
}

type Initiate = (args: { appName: string; callbackUrl: string }) => Promise<{ redirect_url?: string } | null | undefined>

/** `gone`: the component went away while the route answered; nothing opens and nothing settles. */
type Started = { readonly kind: 'window'; readonly popup: Window | null } | { readonly kind: 'gone' } | ConnectOutcome

const GONE: Started = { kind: 'gone' }

interface SignInRequest {
  readonly app: string
  readonly label: string
  /** The window opened on the click (`blank-first`), or null. */
  readonly blank: Window | null
  readonly mode: WindowMode
  readonly whenBlocked: WhenBlocked
  /** False once the component that asked is gone. */
  readonly alive: () => boolean
}

/** Where the provider sends the person back: the callback page, naming the app. */
export function connectCallbackUrl(app: string): string {
  return `${window.location.origin}${CALLBACK_PATH}?connected=${encodeURIComponent(app)}`
}

function openSignInWindow(url: string, label: string): Window | null {
  const left = window.screenX + (window.outerWidth - WINDOW_WIDTH) / 2
  const top = window.screenY + (window.outerHeight - WINDOW_HEIGHT) / 2
  return window.open(url, `Connect ${label}`, `width=${WINDOW_WIDTH},height=${WINDOW_HEIGHT},left=${left},top=${top}`)
}

function messageOf(error: unknown): string {
  return error instanceof Error && error.message ? error.message : START_FAILED
}

/** Asks the route, then opens (or reuses) the sign-in window; never throws. When the component is
 * gone by the time the route answers, no window opens and the blank one is closed. */
async function startSignIn(initiate: Initiate, { app, label, blank, mode, whenBlocked, alive }: SignInRequest): Promise<Started> {
  try {
    const answer = await initiate({ appName: app, callbackUrl: connectCallbackUrl(app) })
    if (!alive()) {
      blank?.close()
      return GONE
    }
    const url = answer?.redirect_url
    if (!url) {
      blank?.close()
      return CONNECTED
    }
    if (mode === 'after-answer') {
      const popup = openSignInWindow(url, label)
      return !popup && whenBlocked === 'say-so' ? BLOCKED : { kind: 'window', popup }
    }
    if (!blank || blank.closed) {
      // say-so: the person closed the blank window while the route answered
      if (whenBlocked === 'say-so') return BLOCKED
      window.location.href = url
      return REDIRECTED
    }
    blank.location.href = url
    return { kind: 'window', popup: blank }
  } catch (error) {
    blank?.close()
    return alive() ? { kind: 'failed', message: messageOf(error) } : GONE
  }
}

/** Calls `onClosed` once the window is closed (or never opened), or once GIVE_UP_MS has passed. */
function watchUntilClosed(popup: Window | null, onClosed: () => void): () => void {
  const poll = setInterval(() => {
    if (popup && !popup.closed) return
    stop()
    onClosed()
  }, CLOSED_POLL_MS)
  const limit = setTimeout(() => {
    stop()
    onClosed()
  }, GIVE_UP_MS)
  function stop() {
    clearInterval(poll)
    clearTimeout(limit)
  }
  return stop
}

/** The callback page's message, for the app being connected (or naming none), settles it. */
function useConnectedMessage(
  pending: MutableRefObject<Pending | null>,
  settle: (app: string, outcome: ConnectOutcome) => void,
) {
  useEffect(() => {
    function onMessage(event: MessageEvent) {
      const data = event.data as ComposioConnectedMessage | null
      if (event.origin !== window.location.origin || data?.type !== CONNECTED_MESSAGE) return
      const app = pending.current?.app
      const named = (data.app || '').toUpperCase()
      if (!app || (named && named !== app.toUpperCase())) return
      settle(app, isComposioConnectSuccess(data) ? CONNECTED : ENDED)
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [pending, settle])
}

export function useConnectApp({ windowMode, whenBlocked = 'go-there', checkConnected, onSettled }: ConnectAppOptions): ConnectAppControl {
  const initiate = useInitiateConnection().mutateAsync
  const [connecting, setConnecting] = useState<string | null>(null)
  const pending = useRef<Pending | null>(null)
  const mounted = useRef(false)

  const settle = useCallback((app: string, outcome: ConnectOutcome) => {
    const current = pending.current
    if (!current || current.app !== app) return
    current.stop()
    pending.current = null
    setConnecting(null)
    onSettled(app, outcome, current.label)
  }, [onSettled])

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      pending.current?.stop()
      pending.current = null
    }
  }, [])
  useConnectedMessage(pending, settle)

  const afterClose = useCallback((app: string) => {
    checkConnected(app).then(
      (now) => settle(app, now ? CONNECTED : UNFINISHED),
      () => settle(app, UNFINISHED),
    )
  }, [checkConnected, settle])

  const connect = useCallback(async (app: string, label: string) => {
    if (pending.current) return
    const blank = windowMode === 'blank-first' ? openSignInWindow(BLANK_PAGE, label) : null
    // Blocked, and this page must not leave: say so before any sign-in starts on the server.
    if (windowMode === 'blank-first' && whenBlocked === 'say-so' && (!blank || blank.closed)) {
      return onSettled(app, BLOCKED, label)
    }
    pending.current = { app, label, stop: () => undefined }
    setConnecting(app)
    const request = { app, label, blank, mode: windowMode, whenBlocked, alive: () => mounted.current }
    const started = await startSignIn(initiate, request)
    if (started.kind === 'gone') return
    if (started.kind !== 'window') return settle(app, started)
    const stop = watchUntilClosed(started.popup, () => afterClose(app))
    const current = pending.current
    if (current && current.app === app) pending.current = { ...current, stop }
    else stop()
  }, [windowMode, whenBlocked, initiate, settle, afterClose, onSettled])

  return { connecting, connect }
}
