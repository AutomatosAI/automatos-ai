'use client'

/**
 * PRD-286 W4 — the inline connect card under Auto's reply, for each app it asked the person to connect
 * (`platform_connect_app` answered with a sign-in, or it gave an agent an app that is not connected: the reply's
 * live `connectApps`, else its saved `connect_app@1`
 * parts, lib/chat/turn-parts.ts). The card is the onboarding one (components/onboarding/connect-app-card.tsx): it
 * starts the sign-in through the shared hook, shows connecting, connected and failed, offers Connect to an owner or
 * admin only, and shows an app connected already (say, before a reload) as connected.
 *
 * PRD-286 W5: an app whose sign-in expired reads so, with Reconnect, as the onboarding cards do. Which apps expired
 * comes from the workspace apps read the Tools page uses (`GET /api/tools/connected`, one shared cache): one read
 * for the group of cards, none per card.
 */
import { useMemo } from 'react'

import { ConnectAppCard } from '@/components/onboarding/connect-app-card'
import { useWorkspaceApps } from '@/hooks/use-tools-api'
import { expiredAppNames } from '@/lib/tools/app-types'
import type { TurnConnectApp } from '@/types'

/** The avatar's width and gap (w-8 + space-x-3), so a card lines up with the message's bubble. */
const ALIGNED_CLASS = 'max-w-[92%] space-y-2 pl-11'
const NONE: ReadonlySet<string> = new Set()

export interface ThreadConnectAppsProps {
  readonly apps: readonly TurnConnectApp[]
  /** The wrapper's class: by default Studio's, lined up with the message's bubble (a theme's ReplyExtras passes its own). */
  readonly className?: string
}

/** The apps whose sign-in expired, upper-cased; read only when there are cards to draw. */
function useExpiredApps(enabled: boolean): ReadonlySet<string> {
  const { data } = useWorkspaceApps({ enabled })
  return useMemo(() => (data ? expiredAppNames(data.needs_connecting) : NONE), [data])
}

/** A connect card for each app the reply asked for, lined up with its bubble; nothing when it asked for none. */
export function ThreadConnectApps({ apps, className = ALIGNED_CLASS }: ThreadConnectAppsProps) {
  const expired = useExpiredApps(apps.length > 0)
  if (apps.length === 0) return null
  return (
    <div className={className} data-testid="thread-connect-apps">
      {apps.map((app) => (
        <ConnectAppCard
          key={app.appName}
          appName={app.appName}
          displayName={app.displayName}
          expired={expired.has(app.appName.toUpperCase())}
          missingScopes={app.missingScopes}
          reconnectReason={app.reconnectReason}
          scopeTier={app.scopeTier}
          forceReauth={app.forceReauth}
          setupCardHint={app.setupCardHint}
        />
      ))}
    </div>
  )
}
