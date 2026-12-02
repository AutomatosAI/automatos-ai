'use client'

import { useWorkspace } from '@/components/workspace-provider'
import { useWorkspaceApps } from '@/hooks/use-tools-api'
import { needsConnectingReason } from '@/lib/tools/app-types'
import type { NeedsConnectingApp } from '@/lib/tools/app-types'
import { ConnectAppCard } from './connect-app-card'

/**
 * PRD-222 US-019 (W2·S3) — the chat-surface mount for inline connect cards.
 *
 * During the build stage of onboarding (`onboarding.stage === 'building'`), Auto
 * "requests the 1–2 app connections inline" (see the OnboardingSection building
 * block). This surfaces a {@link ConnectAppCard} in chat for each app the
 * workspace's agents need and the workspace has not connected: `needs_connecting`
 * of `GET /api/tools/connected` (PRD-286 §4.2), the same read the Tools page's
 * Needs connecting section draws. It renders nothing when nothing is needed.
 *
 * PRD-286 W5: an app whose sign-in expired is in that list too; its card says so and offers Reconnect.
 */
function uniqueApps(apps: readonly NeedsConnectingApp[]): NeedsConnectingApp[] {
  const seen = new Set<string>()
  return apps.filter((app) => {
    const name = app.app_name.toUpperCase()
    if (seen.has(name)) return false
    seen.add(name)
    return true
  })
}

export function OnboardingConnectCards({ className = '' }: { className?: string }) {
  const { workspace } = useWorkspace()
  const isBuilding = workspace?.onboarding?.stage === 'building'
  const { data } = useWorkspaceApps({ enabled: isBuilding })

  if (!isBuilding) return null

  const needed = uniqueApps(data?.needs_connecting ?? [])
  if (needed.length === 0) return null

  return (
    <div
      data-testid="onboarding-connect-cards"
      className={['space-y-2', className].filter(Boolean).join(' ')}
    >
      {needed.map((app) => (
        <ConnectAppCard
          key={app.app_name}
          appName={app.app_name}
          displayName={app.display_name ?? undefined}
          expired={needsConnectingReason(app) === 'expired'}
        />
      ))}
    </div>
  )
}
