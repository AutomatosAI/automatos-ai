'use client'

import { useState, type ReactNode } from 'react'
import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { useWorkspace } from '@/components/workspace-provider'
import { useWorkspaceApps } from '@/hooks/use-tools-api'
import { needsConnectingReason } from '@/lib/tools/app-types'
import type { NeedsConnectingApp } from '@/lib/tools/app-types'
import { cn } from '@/lib/utils'
import { ConnectAppCard } from './connect-app-card'

/**
 * PRD-222 US-019 (W2·S3) — the chat-surface mount for inline connect cards.
 *
 * During the build stage of onboarding (`onboarding.stage === 'building'`), Auto
 * "requests the 1–2 app connections inline" (see the OnboardingSection building
 * block). This surfaces a {@link ConnectAppCard} in chat for the apps the
 * workspace's agents need and the workspace has not connected: `needs_connecting`
 * of `GET /api/tools/connected` (PRD-286 §4.2), the same read the Tools page's
 * Needs connecting section draws. PRD-315 5.6: one app at a time; when more than
 * one is needed, "Next app" goes round them, so any of them can be connected
 * first. When nothing is needed it draws `otherwise`, or nothing.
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

interface NextAppProps {
  readonly position: number
  readonly total: number
  readonly onNext: () => void
}

/** Which of the needed apps shows, and the way to the next one. */
function NextApp({ position, total, onNext }: NextAppProps) {
  return (
    <div className="flex items-center justify-between gap-3 px-1 text-xs text-muted-foreground">
      <span>App {position} of {total}</span>
      <button
        type="button"
        onClick={onNext}
        className={cn('rounded-sm font-medium text-foreground underline underline-offset-[3px]', FOCUS_RING, TOUCH_TARGET)}
      >
        Next app
      </button>
    </div>
  )
}

export interface OnboardingConnectCardsProps {
  readonly className?: string
  readonly otherwise?: ReactNode
}

export function OnboardingConnectCards({ className = '', otherwise = null }: OnboardingConnectCardsProps) {
  const { workspace } = useWorkspace()
  const isBuilding = workspace?.onboarding?.stage === 'building'
  const { data } = useWorkspaceApps({ enabled: isBuilding })
  const [step, setStep] = useState(0)

  const needed = isBuilding ? uniqueApps(data?.needs_connecting ?? []) : []
  if (needed.length === 0) return <>{otherwise}</>

  const index = step % needed.length
  const app = needed[index]
  return (
    <div
      data-testid="onboarding-connect-cards"
      className={['space-y-2', className].filter(Boolean).join(' ')}
    >
      <ConnectAppCard
        key={app.app_name}
        appName={app.app_name}
        displayName={app.display_name ?? undefined}
        expired={needsConnectingReason(app) === 'expired'}
      />
      {needed.length > 1 && <NextApp position={index + 1} total={needed.length} onNext={() => setStep(index + 1)} />}
    </div>
  )
}
