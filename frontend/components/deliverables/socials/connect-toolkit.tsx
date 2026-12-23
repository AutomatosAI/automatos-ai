'use client'

/**
 * PRD-318 US-201.3 — Connect a toolkit the workspace has not connected yet, using the shared
 * connect hook (`hooks/use-connect-app.ts`), so every sign-in outcome (connected, refused,
 * blocked, closed, slow, late, or server refusal message) is reported honestly, and workspace
 * members who may not connect see "Ask an owner or admin to connect".
 */
import { useCallback, useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { Loader2, Plug } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { ASK_TO_CONNECT, CONNECTING } from '@/components/tools/copy'
import { useCanConnectApps, useCheckConnected } from '@/components/tools/use-tools-connect'
import { CONNECTED_MESSAGE, useConnectApp } from '@/hooks/use-connect-app'
import type { ConnectOutcome } from '@/hooks/use-connect-app'
import { WORKSPACE_APPS_KEY } from '@/hooks/use-tools-api'

export { CONNECTED_MESSAGE }

interface ConnectToolkitProps {
  toolkit: string
  label: string
  /** What connecting it brings, e.g. "your Fish Audio voices". */
  purpose: string
}

interface ToolkitStatus {
  readonly tone: 'done' | 'problem'
  readonly text: string
}

/** The connect flow ends in a window of its own: read the page's choices again when it reports
 * back (CONNECTED_MESSAGE from this origin) or when the page gets the focus back. */
export function useRefetchOnConnect(refetch: () => unknown): void {
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (event.origin === window.location.origin && event.data?.type === CONNECTED_MESSAGE) void refetch()
    }
    const onFocus = () => void refetch()
    window.addEventListener('message', onMessage)
    window.addEventListener('focus', onFocus)
    return () => {
      window.removeEventListener('message', onMessage)
      window.removeEventListener('focus', onFocus)
    }
  }, [refetch])
}

function statusForOutcome(outcome: ConnectOutcome, label: string): ToolkitStatus | null {
  switch (outcome.kind) {
    case 'connected':
      return { tone: 'done', text: `${label} is connected.` }
    case 'ended':
      return { tone: 'problem', text: `${label} didn't connect. Try again.` }
    case 'unfinished':
      return { tone: 'problem', text: `The ${label} sign-in window closed before it finished. Try again.` }
    case 'slow':
      return { tone: 'problem', text: `Still waiting for the ${label} sign-in. Finish in the sign-in window, or press Connect to try again.` }
    case 'blocked':
      return { tone: 'problem', text: `Your browser blocked the sign-in window for ${label}. Allow pop-ups for this site, then try again.` }
    case 'failed':
      return { tone: 'problem', text: outcome.message }
    case 'redirected':
      return null
  }
}

export function ConnectToolkit({ toolkit, label, purpose }: ConnectToolkitProps) {
  const permission = useCanConnectApps()
  const queryClient = useQueryClient()
  const checkConnected = useCheckConnected()
  const [status, setStatus] = useState<ToolkitStatus | null>(null)

  const onSettled = useCallback((_app: string, outcome: ConnectOutcome, name: string) => {
    setStatus(statusForOutcome(outcome, name))
    if (outcome.kind === 'connected') {
      void queryClient.invalidateQueries({ queryKey: WORKSPACE_APPS_KEY })
      void queryClient.invalidateQueries({ queryKey: ['composio', 'connections'] })
    }
  }, [queryClient])

  const control = useConnectApp({ windowMode: 'blank-first', whenBlocked: 'say-so', checkConnected, onSettled })
  const busy = control.connecting !== null

  if (permission === 'no') {
    return (
      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <span>{ASK_TO_CONNECT} {label} to use {purpose}.</span>
      </div>
    )
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button
        type="button"
        size="sm"
        variant="outline"
        disabled={busy || permission === 'unknown'}
        onClick={() => {
          setStatus(null)
          control.connect(toolkit.toUpperCase(), label)
        }}
      >
        {busy ? <Loader2 className="mr-1.5 h-4 w-4 animate-spin" aria-hidden /> : <Plug className="mr-1.5 h-4 w-4" aria-hidden />}
        {busy ? CONNECTING : `Connect ${label}`}
      </Button>
      <span className="text-xs text-muted-foreground">Connect it to use {purpose}.</span>
      {status && (
        <span
          role={status.tone === 'problem' ? 'alert' : 'status'}
          className={status.tone === 'problem' ? 'text-xs text-destructive' : 'text-xs text-[hsl(var(--success))]'}
        >
          {status.text}
        </span>
      )}
    </div>
  )
}
