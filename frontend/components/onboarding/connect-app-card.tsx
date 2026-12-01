'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, ExternalLink, Loader2, Plug, AlertCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useConnectedApps } from '@/hooks/use-composio-api'
import type { ComposioConnection } from '@/hooks/use-composio-api'
import { isComposioConnectSuccess } from '@/components/tools/composio-connection-message'
import type { ComposioConnectedMessage } from '@/components/tools/composio-connection-message'
import { CONNECTED_MESSAGE, useConnectApp } from '@/hooks/use-connect-app'
import type { ConnectOutcome } from '@/hooks/use-connect-app'

/**
 * PRD-222 US-019 (W2·S3) — the inline Composio connect card.
 *
 * A chat status card (same shape as US-013/US-015's power-up / intake cards)
 * that connects ONE app Auto asked for, without leaving the conversation.
 *
 * PRD-286 W2: the connect itself is the shared hook (hooks/use-connect-app.ts),
 * taken from this card and now used by the Tools page too: POST
 * /api/composio/connect/{app}, the hosted sign-in in a window opened once the
 * route answers, the callback page's `COMPOSIO_CONNECTED` message, and a refetch
 * of the connection list when the window closes. The card reflects the result
 * inline: connecting → connected / couldn't-connect. A blocked window reads as a
 * window closed without connecting: the card goes back to Connect, as before.
 * A `COMPOSIO_CONNECTED` message naming THIS card's app is honoured even when
 * the card did not open the window (the app was connected from another card or
 * the Tools page), as it always was; same origin only.
 */

type CardState = 'idle' | 'connected' | 'failed'

interface ConnectAppCardProps {
  /** Canonical app key Auto asked for (e.g. "GMAIL"); matched case-insensitively. */
  appName: string
  /** Friendly label; defaults to a title-cased app name. */
  displayName?: string
  /** Fired once when this app transitions to connected. */
  onConnected?: (appName: string) => void
}

function titleCase(name: string): string {
  const lower = name.replace(/[_-]+/g, ' ').toLowerCase()
  return lower.charAt(0).toUpperCase() + lower.slice(1)
}

function isActiveIn(connections: readonly ComposioConnection[], canonical: string): boolean {
  return connections.some((c) => (c.app_name || '').toUpperCase() === canonical && c.status === 'active')
}

/**
 * A connect of `canonical` that this card did not start (another card, the Tools page): the
 * callback's message names the app, from this origin. While the card's own connect runs, the
 * shared hook settles it instead, so `idle` is false then.
 */
function useConnectedElsewhere(canonical: string, idle: boolean, onOutcome: (outcome: ConnectOutcome) => void) {
  useEffect(() => {
    if (!idle) return undefined
    function onMessage(event: MessageEvent) {
      const data = event.data as ComposioConnectedMessage | null
      if (event.origin !== window.location.origin || data?.type !== CONNECTED_MESSAGE) return
      if ((data.app || '').toUpperCase() !== canonical) return
      onOutcome(isComposioConnectSuccess(data) ? { kind: 'connected' } : { kind: 'ended' })
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [canonical, idle, onOutcome])
}

/** The card's own words for an outcome that is not "connected". */
function failureOf(outcome: ConnectOutcome, label: string): string | null {
  if (outcome.kind === 'ended') return `${label} didn't finish connecting. Try again.`
  if (outcome.kind === 'failed') return `Couldn't start the ${label} connection. Try again.`
  return null
}

export function ConnectAppCard({ appName, displayName, onConnected }: ConnectAppCardProps) {
  const canonical = (appName || '').toUpperCase()
  const label = displayName || titleCase(appName || '')

  const { data: connections = [], refetch } = useConnectedApps()

  const [state, setState] = useState<CardState>('idle')
  const [error, setError] = useState<string | null>(null)
  const firedRef = useRef(false)

  // Is this app already active in the workspace's connection list?
  const isActiveInList = useMemo(() => isActiveIn(connections, canonical), [connections, canonical])

  const markConnected = useCallback(() => {
    setState('connected')
    setError(null)
    if (!firedRef.current) {
      firedRef.current = true
      onConnected?.(canonical)
    }
  }, [canonical, onConnected])

  // The connection list is the source of truth: once this app shows active
  // (initial mount, a refetch, or a lazy pending→active upgrade), reflect it.
  useEffect(() => {
    if (isActiveInList) markConnected()
  }, [isActiveInList, markConnected])

  const checkConnected = useCallback(
    async () => isActiveIn((await refetch()).data ?? [], canonical),
    [refetch, canonical],
  )

  const onSettled = useCallback((_app: string, outcome: ConnectOutcome) => {
    if (outcome.kind === 'connected' || outcome.kind === 'ended') void refetch()
    if (outcome.kind === 'connected') return markConnected()
    const failure = failureOf(outcome, label)
    setState(failure ? 'failed' : 'idle')
    setError(failure)
  }, [refetch, markConnected, label])

  const control = useConnectApp({ windowMode: 'after-answer', checkConnected, onSettled })
  const settledElsewhere = useCallback((outcome: ConnectOutcome) => onSettled(canonical, outcome), [onSettled, canonical])
  useConnectedElsewhere(canonical, control.connecting === null && state !== 'connected', settledElsewhere)

  const handleConnect = useCallback(() => {
    if (state === 'connected' || control.connecting) return
    setError(null)
    control.connect(canonical, label)
  }, [state, control, canonical, label])

  const connected = state === 'connected'
  const connecting = !connected && control.connecting !== null
  const shownState = connecting ? 'connecting' : state

  return (
    <div
      data-testid="connect-app-card"
      data-app={canonical}
      data-state={shownState}
      className="bg-card/50 backdrop-blur border border-primary/20 rounded-xl p-4 space-y-3 max-w-md"
    >
      <div className="flex items-center gap-2">
        {connected ? (
          <CheckCircle2 className="w-4 h-4 text-success shrink-0" />
        ) : connecting ? (
          <Loader2 className="w-4 h-4 text-primary shrink-0 animate-spin" />
        ) : (
          <Plug className="w-4 h-4 text-primary shrink-0" />
        )}
        <span className="text-sm font-medium text-foreground">
          {connected ? `${label} connected` : `Connect ${label}`}
        </span>
      </div>

      {!connected && (
        <p className="text-sm text-foreground/80 leading-snug">
          {connecting
            ? `Finish signing in to ${label} in the popup — I'll pick it up here.`
            : `Auto needs ${label} for this setup. Connect it right here — it opens a secure sign-in and comes straight back.`}
        </p>
      )}

      {connected && (
        <p data-testid="connect-app-done" className="text-sm text-foreground/80 leading-snug">
          {label} is connected — Auto can use it now.
        </p>
      )}

      {error && (
        <div
          data-testid="connect-app-error"
          className="flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 p-2.5 text-xs text-destructive"
        >
          <AlertCircle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {!connected && (
        <Button
          type="button"
          size="sm"
          onClick={handleConnect}
          disabled={connecting}
          data-testid="connect-app-button"
          className="w-full"
        >
          {connecting ? (
            <>
              <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
              Connecting…
            </>
          ) : (
            <>
              <ExternalLink className="w-3.5 h-3.5 mr-1.5" />
              Connect {label}
            </>
          )}
        </Button>
      )}
    </div>
  )
}
