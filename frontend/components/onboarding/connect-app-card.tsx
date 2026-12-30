'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, ExternalLink, Loader2, Plug, AlertCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useConnectedApps } from '@/hooks/use-composio-api'
import type { ComposioConnection } from '@/hooks/use-composio-api'
import { isComposioConnectSuccess } from '@/components/tools/composio-connection-message'
import type { ComposioConnectedMessage } from '@/components/tools/composio-connection-message'
import { ConnectPending } from '@/components/tools/connect-control'
import { ASK_TO_CONNECT, CONNECT, RECONNECT } from '@/components/tools/copy'
import { useCanConnectApps } from '@/components/tools/use-tools-connect'
import type { ConnectPermission } from '@/components/tools/use-tools-connect'
import { CONNECTED_MESSAGE, useConnectApp } from '@/hooks/use-connect-app'
import type { ConnectOutcome } from '@/hooks/use-connect-app'

/**
 * PRD-222 US-019 (W2·S3) — the inline Composio connect card.
 *
 * A chat status card (same shape as US-013/US-015's power-up / intake cards)
 * that connects ONE app Auto asked for, without leaving the conversation.
 *
 * PRD-286 W2 & PRD-318 US-202.1: the connect itself is the shared hook (hooks/use-connect-app.ts),
 * used by the Tools page and agent Tools tab too: opening a blank sign-in window on click
 * (`blank-first`, `whenBlocked: 'say-so'`), calling POST /api/composio/connect/{app}, redirecting
 * the popup to the hosted sign-in, listening for the callback page's `COMPOSIO_CONNECTED` message,
 * and refetching when the window closes. A blocked window stays on the page and tells the person
 * to allow pop-ups for this site. A `COMPOSIO_CONNECTED` message naming THIS card's app is honoured
 * even when the card did not open the window (the app was connected from another card or the Tools
 * page), as it always was; same origin only.
 *
 * PRD-286 W4: Auto's replies draw this card too, for a `connect_app@1` part
 * (lib/chat/turn-parts.ts). Who may connect is the Tools page's three-state
 * permission (components/tools/use-tools-connect.ts): an owner or admin gets the
 * button; anyone else reads "Ask an owner or admin to connect" (the connect route
 * would refuse them); while the role is not known, neither shows. Whether the app
 * is connected already is the connection list's answer, as before: until that
 * list has answered the first time, no button shows either, so a reloaded reply
 * for an app connected since never offers Connect first.
 */

type CardState = 'idle' | 'connected' | 'failed'

interface ConnectAppCardProps {
  /** Canonical app key Auto asked for (e.g. "GMAIL"); matched case-insensitively. */
  appName: string
  /** Friendly label; defaults to a title-cased app name. */
  displayName?: string
  /** Fired once when this app transitions to connected. */
  onConnected?: (appName: string) => void
  /** PRD-286 W5: the app was connected and its sign-in expired: the card says so and offers Reconnect. */
  expired?: boolean
  /** Track B (IDEA-068): missing OAuth scopes on HTTP 403 insufficient scope — forces reconnect even if active. */
  missingScopes?: readonly string[]
  reconnectReason?: string | null
  /** PRD-326 Wave 2A: target Composio scope tier (`read_only` or `write_approved`). */
  scopeTier?: 'read_only' | 'write_approved'
  /** PRD-326 Wave 2A: force OAuth re-authorization even when an active read-only connection exists. */
  forceReauth?: boolean
  setupCardHint?: string
}

/** What stands where the button goes: the button, the ask line, or the button's space left empty. */
type CardAction = 'button' | 'ask' | 'pending'

/** `listPending`: the connection list has not answered yet (no data and no error; a query still waiting on
 * sign-in counts too). A list that failed does not hold Connect back. */
function actionOf(permission: ConnectPermission, listPending: boolean): CardAction {
  if (permission === 'unknown' || listPending) return 'pending'
  return permission === 'yes' ? 'button' : 'ask'
}

const NO_CONNECTIONS: readonly ComposioConnection[] = []

function titleCase(name: string): string {
  const lower = name.replace(/[_-]+/g, ' ').toLowerCase()
  return lower.charAt(0).toUpperCase() + lower.slice(1)
}

function activeSignature(connections: readonly ComposioConnection[], canonical: string): string | null {
  const row = connections.find(
    (c) => (c.app_name || '').toUpperCase() === canonical && (c.status || '').toLowerCase() === 'active',
  )
  if (!row) return null
  return `${row.connection_id ?? ''}|${row.connected_at ?? ''}|${(row.scope_tier ?? '').toLowerCase()}`
}

function hasActiveTier(connections: readonly ComposioConnection[], canonical: string, tier: string): boolean {
  return connections.some(
    (c) =>
      (c.app_name || '').toUpperCase() === canonical &&
      (c.status || '').toLowerCase() === 'active' &&
      (c.scope_tier || '').toLowerCase() === tier,
  )
}

function isActiveIn(connections: readonly ComposioConnection[], canonical: string): boolean {
  return activeSignature(connections, canonical) !== null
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
  if (outcome.kind === 'slow') return `Still waiting for the ${label} sign-in. Finish in the sign-in window, or press Connect to try again.`
  if (outcome.kind === 'blocked') return `Your browser blocked the sign-in window for ${label}. Allow pop-ups for this site, then try again.`
  if (outcome.kind === 'failed') return `Couldn't start the ${label} connection. Try again.`
  return null
}

interface LedeProps {
  readonly label: string
  readonly connecting: boolean
  readonly action: CardAction
  readonly expired: boolean
  readonly scopeMismatch: boolean
  readonly writeUpgrade: boolean
  readonly reconnectReason?: string | null
}

function ledeOf({ label, connecting, action, expired, scopeMismatch, writeUpgrade, reconnectReason }: LedeProps): string {
  if (connecting) return `Finish signing in to ${label} in the popup — I'll pick it up here.`
  if (writeUpgrade) {
    const why = reconnectReason || `${label} requires write_approved access before Auto can run this automation.`
    return action === 'ask' ? why : `${why} Authorize write access below.`
  }
  if (scopeMismatch) {
    const why = reconnectReason || `${label} needs updated permissions before Auto can complete this action.`
    return action === 'ask' ? why : `${why} Reconnect it below to grant the updated scopes.`
  }
  const why = expired ? `The sign-in to ${label} has expired.` : `Auto needs ${label} for this.`
  if (action === 'ask') return why
  const verb = expired ? RECONNECT : CONNECT
  return `${why} ${verb} it right here — it opens a secure sign-in and comes straight back.`
}

function CardLede(props: LedeProps) {
  return <p className="text-sm text-foreground/80 leading-snug">{ledeOf(props)}</p>
}

interface CardButtonProps {
  readonly action: CardAction
  readonly ctaLabel: string
  readonly connecting: boolean
  readonly onConnect: () => void
}

/** Connect for an owner or admin; who can, for anyone else; the empty space while either is not known. */
function CardButton({ action, ctaLabel, connecting, onConnect }: CardButtonProps) {
  if (action === 'pending') return <ConnectPending className="w-full" />
  if (action === 'ask') {
    return <p data-testid="ask-to-connect" className="text-xs text-muted-foreground">{ASK_TO_CONNECT}</p>
  }
  return (
    <Button type="button" size="sm" onClick={onConnect} disabled={connecting} data-testid="connect-app-button" className="w-full">
      {connecting ? (
        <>
          <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
          Connecting…
        </>
      ) : (
        <>
          <ExternalLink className="w-3.5 h-3.5 mr-1.5" />
          {ctaLabel}
        </>
      )}
    </Button>
  )
}

export function ConnectAppCard({
  appName,
  displayName,
  onConnected,
  expired = false,
  missingScopes,
  reconnectReason,
  scopeTier,
  forceReauth = false,
}: ConnectAppCardProps) {
  const canonical = (appName || '').toUpperCase()
  const label = displayName || titleCase(appName || '')
  const scopeMismatch = missingScopes !== undefined || Boolean(reconnectReason)

  const { data, refetch, isError } = useConnectedApps()
  const connections = data ?? NO_CONNECTIONS
  const permission = useCanConnectApps()

  const [state, setState] = useState<CardState>('idle')
  const [error, setError] = useState<string | null>(null)
  const firedRef = useRef(false)

  const currentSig = useMemo(() => activeSignature(connections, canonical), [connections, canonical])
  const hasReadOnly = useMemo(() => hasActiveTier(connections, canonical, 'read_only'), [connections, canonical])
  const hasWriteTier = useMemo(() => hasActiveTier(connections, canonical, 'write_approved'), [connections, canonical])
  const writeUpgrade = scopeTier === 'write_approved' && (forceReauth || (hasReadOnly && !hasWriteTier))
  const requiresReauth = forceReauth || scopeMismatch || writeUpgrade
  const isActiveInList = currentSig !== null
  const baselineSigRef = useRef<string | null>(currentSig)
  const reconnectStartedRef = useRef(false)

  const markConnected = useCallback(() => {
    setState('connected')
    setError(null)
    if (!firedRef.current) {
      firedRef.current = true
      onConnected?.(canonical)
    }
  }, [canonical, onConnected])

  // Do not auto-collapse on an existing active connection when forceReauth, scopeMismatch, or write-tier upgrade is required.
  useEffect(() => {
    if (isActiveInList && !requiresReauth) markConnected()
  }, [isActiveInList, requiresReauth, markConnected])

  const checkConnected = useCallback(async () => {
    const fresh = (await refetch()).data ?? []
    if (!requiresReauth) return isActiveIn(fresh, canonical)
    if (!reconnectStartedRef.current) return false
    if (scopeTier === 'write_approved' && hasActiveTier(fresh, canonical, 'write_approved')) return true
    const nextSig = activeSignature(fresh, canonical)
    return nextSig !== null && nextSig !== '||' && nextSig !== baselineSigRef.current
  }, [requiresReauth, scopeTier, refetch, canonical])

  const onSettled = useCallback((_app: string, outcome: ConnectOutcome) => {
    if (outcome.kind === 'connected' || outcome.kind === 'ended') void refetch()
    if (outcome.kind === 'connected') return markConnected()
    const failure = failureOf(outcome, label)
    setState(failure ? 'failed' : 'idle')
    setError(failure)
  }, [refetch, markConnected, label])

  const control = useConnectApp({
    windowMode: 'blank-first',
    whenBlocked: 'say-so',
    forceReauth: requiresReauth,
    scopeTier,
    checkConnected,
    onSettled,
  })
  const settledElsewhere = useCallback((outcome: ConnectOutcome) => onSettled(canonical, outcome), [onSettled, canonical])
  useConnectedElsewhere(canonical, control.connecting === null && !control.waitingLate && state !== 'connected', settledElsewhere)

  const handleConnect = useCallback(() => {
    if (state === 'connected' || control.connecting) return
    baselineSigRef.current = currentSig
    reconnectStartedRef.current = true
    setError(null)
    control.connect(canonical, label)
  }, [state, control, canonical, label, currentSig])

  const connected = state === 'connected'
  const connecting = !connected && control.connecting !== null
  const shownState = connecting ? 'connecting' : state
  const action = actionOf(permission, data === undefined && !isError)
  const verb = expired || scopeMismatch || forceReauth ? RECONNECT : CONNECT
  const ctaLabel = writeUpgrade ? `Upgrade ${label} to Write Access` : `${verb} ${label}`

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
          {connected ? `${label} connected` : ctaLabel}
        </span>
      </div>

      {!connected && (
        <CardLede
          label={label}
          connecting={connecting}
          action={action}
          expired={expired}
          scopeMismatch={scopeMismatch}
          writeUpgrade={writeUpgrade}
          reconnectReason={reconnectReason}
        />
      )}

      {!connected && missingScopes && missingScopes.length > 0 && (
        <div data-testid="connect-app-missing-scopes" className="flex flex-wrap gap-1">
          {missingScopes.map((scope) => (
            <span key={scope} className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground">
              {scope}
            </span>
          ))}
        </div>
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
        <CardButton action={action} ctaLabel={ctaLabel} connecting={connecting} onConnect={handleConnect} />
      )}
    </div>
  )
}
