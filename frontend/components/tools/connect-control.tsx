'use client'

/**
 * PRD-286 Wave 2 — the Connect button of an app card. It connects at once: its click never reaches
 * the card, so it does not open the details popup. Someone who may not connect (an editor or a
 * viewer) reads who can, instead of a button. While the role is not known yet neither shows: an
 * empty space of the button's size holds the card still.
 *
 * PRD-286 W5: for an app whose sign-in expired the button reads Reconnect; the flow is the same.
 */
import type { MouseEvent } from 'react'
import { ExternalLink, Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { ASK_TO_CONNECT, CONNECT, CONNECTING, RECONNECT } from './copy'
import type { ConnectPermission } from './use-tools-connect'

interface ConnectControlProps {
  readonly label: string
  readonly permission: ConnectPermission
  readonly connecting: boolean
  /** Another app's connect is under way: one at a time. */
  readonly busy: boolean
  readonly onConnect: () => void
  readonly className?: string
  /** The app's sign-in expired: the button reads Reconnect. */
  readonly reconnect?: boolean
}

/** The space the Connect button takes, left empty: drawn while the role is not known yet. */
export function ConnectPending({ className }: { readonly className?: string }) {
  return <span data-testid="connect-pending" aria-hidden="true" className={cn('invisible inline-flex h-8 min-w-[6rem]', className)} />
}

export function ConnectControl({ label, permission, connecting, busy, onConnect, className, reconnect = false }: ConnectControlProps) {
  if (permission === 'unknown') return <ConnectPending className={className} />
  if (permission === 'no') {
    return (
      <span data-testid="ask-to-connect" className={cn('text-xs text-muted-foreground', className)}>
        {ASK_TO_CONNECT}
      </span>
    )
  }
  const verb = reconnect ? RECONNECT : CONNECT
  const click = (event: MouseEvent) => {
    event.stopPropagation()
    onConnect()
  }
  return (
    <Button
      size="sm"
      variant="outline"
      onClick={click}
      disabled={connecting || busy}
      aria-label={`${verb} ${label}`}
      className={className}
    >
      {connecting ? <Loader2 className="w-3 h-3 mr-1.5 animate-spin" /> : <ExternalLink className="w-3 h-3 mr-1.5" />}
      {connecting ? CONNECTING : verb}
    </Button>
  )
}
