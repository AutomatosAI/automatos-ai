'use client'

/**
 * PRD-286 Wave 2 & PRD-318 US-201 — the one way the web app connects an app. The Tools page's
 * cards and details popup, the agent Tools tab, the inline connect card in chat, and Socials
 * all use it.
 *
 * `POST /api/composio/connect/{app}` (useInitiateConnection), then the provider's sign-in in a
 * window. The callback page (app/tools/callback/page.tsx) settles the sign-in with the backend
 * and posts `COMPOSIO_CONNECTED` to this window; a poll notices the window closing and asks
 * whether the app is connected now. After GIVE_UP_MS (10 minutes) with the window still open,
 * the connect settles as `slow` ("Still waiting for the sign-in") while still accepting a late
 * success message or a focus check when the person returns to the page.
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
/** Wait the sign-in link's full 10 minutes before settling a still-open window as `slow`. */
export const GIVE_UP_MS = 10 * 60 * 1000
const BLANK_PAGE = 'about:blank'
const START_FAILED = 'The connection could not start. Try again.'

export type ConnectOutcome =
  /** Connected: the callback said so, the route answered with no sign-in, or the list says so after close/focus. */
  | { readonly kind: 'connected' }
  /** The callback said the sign-in ended without connecting. */
  | { readonly kind: 'ended' }
  /** The window closed and the app is still not connected. */
  | { readonly kind: 'unfinished' }
  /** Ten minutes passed while the sign-in window is still open; late success is still accepted. */
  | { readonly kind: 'slow' }
  /** The browser blocked the window, so this page went to the sign-in itself. */
  | { readonly kind: 'redirected' }
  /** The browser blocked the window and the caller said never to leave the page (`whenBlocked: 'say-so'`). */
  | { readonly kind: 'blocked' }
  /** The connect route refused or failed; `message` is the server's words for the person. */
  | { readonly kind: 'failed'; readonly message: string }

const CONNECTED: ConnectOutcome = { kind: 'connected' }
const ENDED: ConnectOutcome = { kind: 'ended' }
const UNFINISHED: ConnectOutcome = { kind: 'unfinished' }
const SLOW: ConnectOutcome = { kind: 'slow' }
const REDIRECTED: ConnectOutcome = { kind: 'redirected' }
const BLOCKED: ConnectOutcome = { kind: 'blocked' }

export type WindowMode = 'blank-first' | 'after-answer'
export type WhenBlocked = 'go-there' | 'say-so'

export interface ConnectAppOptions {
  readonly windowMode: WindowMode
  readonly whenBlocked?: WhenBlocked
  /** Track B (IDEA-068): bypass active-connection short-circuit when re-authorizing for expanded OAuth scopes. */
  readonly forceReauth?: boolean
  /** PRD-326 Wave 2A: target Composio scope tier (`read_only` or `write_approved`). */
  readonly scopeTier?: 'read_only' | 'write_approved' | 'standard'
  /** Whether the app is connected now; asked on close, timeout, or returning focus. */
  readonly checkConnected: (app: string) => Promise<boolean>
  readonly onSettled: (app: string, outcome: ConnectOutcome, label: string) => void
}

export interface ConnectAppControl {
  /** The app whose connect is under way, or null. */
  readonly connecting: string | null
  /** True after a `slow` timeout while still listening for a late sign-in completion. */
  readonly waitingLate: boolean
  /** Connects `app` (its name, e.g. GMAIL); `label` names it to the person. One at a time. */
  readonly connect: (app: string, label: string) => void
}

interface Pending {
  readonly app: string
  readonly label: string
  readonly started: boolean
  readonly stop: () => void
}

interface LateWatch {
  readonly app: string
  readonly label: string
}

type Initiate = (args: {
  appName: string
  callbackUrl: string
  forceReauth?: boolean
  scopeTier?: 'read_only' | 'write_approved' | 'standard'
}) => Promise<{ redirect_url?: string } | null | undefined>
type Started = { readonly kind: 'window'; readonly popup: Window | null } | { readonly kind: 'gone' } | ConnectOutcome
const GONE: Started = { kind: 'gone' }

interface SignInRequest {
  readonly app: string
  readonly label: string
  readonly blank: Window | null
  readonly mode: WindowMode
  readonly whenBlocked: WhenBlocked
  readonly forceReauth?: boolean
  readonly scopeTier?: 'read_only' | 'write_approved' | 'standard'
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

async function startSignIn(initiate: Initiate, { app, label, blank, mode, whenBlocked, forceReauth, scopeTier, alive }: SignInRequest): Promise<Started> {
  try {
    const answer = await initiate({
      appName: app,
      callbackUrl: connectCallbackUrl(app),
      ...(forceReauth ? { forceReauth: true } : {}),
      ...(scopeTier ? { scopeTier } : {}),
    })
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

/** Calls `onClosed` when the window closes, or `onTimedOut` after GIVE_UP_MS if still open. */
function watchSignInWindow(popup: Window | null, onClosed: () => void, onTimedOut: () => void): () => void {
  const poll = setInterval(() => {
    if (popup && !popup.closed) return
    stop()
    onClosed()
  }, CLOSED_POLL_MS)
  const limit = setTimeout(() => {
    stop()
    if (popup && !popup.closed) onTimedOut()
    else onClosed()
  }, GIVE_UP_MS)
  function stop() {
    clearInterval(poll)
    clearTimeout(limit)
  }
  return stop
}

/** Handles callback messages for the active sign-in AND late callbacks after a `slow` timeout. */
function useConnectedMessage(
  pending: MutableRefObject<Pending | null>,
  late: MutableRefObject<LateWatch | null>,
  settle: (app: string, outcome: ConnectOutcome) => void,
  settleLate: (watch: LateWatch, outcome: ConnectOutcome) => void,
) {
  useEffect(() => {
    function onMessage(event: MessageEvent) {
      const data = event.data as ComposioConnectedMessage | null
      if (event.origin !== window.location.origin || data?.type !== CONNECTED_MESSAGE) return
      const named = (data.app || '').toUpperCase()
      const current = pending.current
      if (current && (!named || named === current.app.toUpperCase())) {
        settle(current.app, isComposioConnectSuccess(data) ? CONNECTED : ENDED)
        return
      }
      const lateWatch = late.current
      if (lateWatch && (!named || named === lateWatch.app.toUpperCase())) {
        settleLate(lateWatch, isComposioConnectSuccess(data) ? CONNECTED : ENDED)
      }
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [pending, late, settle, settleLate])
}

/** Re-checks when the person returns focus to this page while a sign-in is open or recently timed out. */
function useFocusRecheck(
  pending: MutableRefObject<Pending | null>,
  late: MutableRefObject<LateWatch | null>,
  checkConnected: (app: string) => Promise<boolean>,
  settle: (app: string, outcome: ConnectOutcome) => void,
  settleLate: (watch: LateWatch, outcome: ConnectOutcome) => void,
) {
  useEffect(() => {
    function onFocus() {
      const current = pending.current
      if (current) {
        if (!current.started) return
        void checkConnected(current.app).then((now) => { if (now) settle(current.app, CONNECTED) }, () => undefined)
        return
      }
      const lateWatch = late.current
      if (!lateWatch) return
      void checkConnected(lateWatch.app).then((now) => {
        if (!now || late.current !== lateWatch) return
        settleLate(lateWatch, CONNECTED)
      }, () => undefined)
    }
    window.addEventListener('focus', onFocus)
    return () => window.removeEventListener('focus', onFocus)
  }, [pending, late, checkConnected, settle, settleLate])
}

function useConnectState(onSettled: ConnectAppOptions['onSettled']) {
  const [connecting, setConnecting] = useState<string | null>(null)
  const [waitingLate, setWaitingLate] = useState(false)
  const pending = useRef<Pending | null>(null)
  const late = useRef<LateWatch | null>(null)
  const mounted = useRef(false)

  const settle = useCallback((app: string, outcome: ConnectOutcome) => {
    const current = pending.current
    if (!current || current.app !== app) return
    current.stop()
    pending.current = null
    setConnecting(null)
    late.current = outcome.kind === 'slow' ? { app, label: current.label } : null
    setWaitingLate(outcome.kind === 'slow')
    onSettled(app, outcome, current.label)
  }, [onSettled])

  const settleLate = useCallback((watch: LateWatch, outcome: ConnectOutcome) => {
    if (late.current !== watch) return
    late.current = null
    setWaitingLate(false)
    onSettled(watch.app, outcome, watch.label)
  }, [onSettled])

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      pending.current?.stop()
      pending.current = null
      late.current = null
    }
  }, [])

  return { connecting, setConnecting, waitingLate, setWaitingLate, pending, late, mounted, settle, settleLate }
}

export function useConnectApp({ windowMode, whenBlocked = 'go-there', forceReauth = false, scopeTier, checkConnected, onSettled }: ConnectAppOptions): ConnectAppControl {
  const initiate = useInitiateConnection().mutateAsync
  const state = useConnectState(onSettled)
  const { pending, late, mounted, settle, settleLate, setConnecting, setWaitingLate } = state

  useConnectedMessage(pending, late, settle, settleLate)
  useFocusRecheck(pending, late, checkConnected, settle, settleLate)

  const checkOutcome = useCallback((app: string, fallback: ConnectOutcome) => {
    checkConnected(app).then((now) => settle(app, now ? CONNECTED : fallback), () => settle(app, fallback))
  }, [checkConnected, settle])

  const connect = useCallback(async (app: string, label: string) => {
    if (pending.current) return
    late.current = null
    setWaitingLate(false)
    const blank = windowMode === 'blank-first' ? openSignInWindow(BLANK_PAGE, label) : null
    if (windowMode === 'blank-first' && whenBlocked === 'say-so' && (!blank || blank.closed)) {
      return onSettled(app, BLOCKED, label)
    }
    pending.current = { app, label, started: false, stop: () => undefined }
    setConnecting(app)
    const request = { app, label, blank, mode: windowMode, whenBlocked, forceReauth, scopeTier, alive: () => mounted.current }
    const started = await startSignIn(initiate, request)
    if (started.kind === 'gone') return
    if (started.kind !== 'window') return settle(app, started)
    const current = pending.current
    if (!current || current.app !== app) {
      started.popup?.close()
      return
    }
    const stop = watchSignInWindow(started.popup, () => checkOutcome(app, UNFINISHED), () => checkOutcome(app, SLOW))
    pending.current = { ...current, started: true, stop }
  }, [windowMode, whenBlocked, forceReauth, scopeTier, initiate, settle, checkOutcome, onSettled, pending, late, mounted, setConnecting, setWaitingLate])

  return { connecting: state.connecting, waitingLate: state.waitingLate, connect }
}
