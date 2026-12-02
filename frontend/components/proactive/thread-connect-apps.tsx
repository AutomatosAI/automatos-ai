'use client'

/**
 * PRD-286 W4 — the inline connect card under Auto's reply, for each app it asked the person to connect
 * (`platform_connect_app` answered with a sign-in: the reply's live `connectApps`, else its saved `connect_app@1`
 * parts, lib/chat/turn-parts.ts). The card is the onboarding one (components/onboarding/connect-app-card.tsx): it
 * starts the sign-in through the shared hook, shows connecting, connected and failed, offers Connect to an owner or
 * admin only, and shows an app connected already (say, before a reload) as connected.
 */
import { ConnectAppCard } from '@/components/onboarding/connect-app-card'
import type { TurnConnectApp } from '@/types'

/** The avatar's width and gap (w-8 + space-x-3), so a card lines up with the message's bubble. */
const ALIGNED_CLASS = 'max-w-[92%] space-y-2 pl-11'

export interface ThreadConnectAppsProps {
  readonly apps: readonly TurnConnectApp[]
}

/** A connect card for each app the reply asked for, lined up with its bubble; nothing when it asked for none. */
export function ThreadConnectApps({ apps }: ThreadConnectAppsProps) {
  if (apps.length === 0) return null
  return (
    <div className={ALIGNED_CLASS} data-testid="thread-connect-apps">
      {apps.map((app) => (
        <ConnectAppCard key={app.appName} appName={app.appName} displayName={app.displayName} />
      ))}
    </div>
  )
}
