'use client'

import { useState, type ReactNode } from 'react'
import Link from 'next/link'
import { Sparkles, X } from 'lucide-react'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { isWorkPaused, useBillingSummary } from '@/hooks/use-billing-summary'
import { CREDITS_EXHAUSTED_CODE } from '@/lib/credits'
import { TOP_UP_HREF } from './trial-exhausted-banner'

/**
 * PRD-304 Wave 1 — proactive low-balance nudge banner.
 *
 * Kept strictly separate from `TrialExhaustedBanner` so the Theme SDK contract
 * for `cards.TrialExhaustedBanner` (paused/exhausted only) stays unchanged.
 * Renders only while metered platform credits are low, the workspace is NOT
 * running on its own keys, and work is NOT paused. When it has nothing to say, or
 * was dismissed, it draws `otherwise` in its place (PRD-315 5.6: the chat shows
 * one card at a time).
 */
export function LowCreditsBanner({
  errorCode,
  className = '',
  otherwise = null,
}: {
  readonly errorCode?: string | null
  readonly className?: string
  readonly otherwise?: ReactNode
}) {
  const { data: summary } = useBillingSummary()
  const isManager = useIsWorkspaceManager()
  const workspaceKey = useWorkspaceOptional()?.workspace?.id ?? 'default'
  const [dismissedFor, setDismissedFor] = useState<string | null>(null)

  if (dismissedFor === workspaceKey) return <>{otherwise}</>
  if (!summary?.low || summary.own_keys || !summary.metered) return <>{otherwise}</>
  if (isWorkPaused(summary) || errorCode === CREDITS_EXHAUSTED_CODE) return <>{otherwise}</>

  const ctaLabel = summary.renewal_date ? 'Top up' : 'Upgrade'

  return (
    <div
      data-testid="low-credits-banner"
      role="status"
      className={`flex items-center justify-between gap-3 rounded-lg border border-warning/30 bg-warning/5 px-3 py-2 text-xs ${className}`.trim()}
    >
      <div className="flex items-center gap-2 text-foreground/90">
        <Sparkles className="h-3.5 w-3.5 shrink-0 text-warning" aria-hidden />
        <span>
          {isManager
            ? summary.billing_open
              ? 'Credits are running low — top up or upgrade to keep runs uninterrupted.'
              : 'Credits are running low — add your own API key in Settings to keep runs uninterrupted.'
            : summary.billing_open
              ? 'Credits are running low — ask your workspace admin to top up or upgrade.'
              : 'Credits are running low — ask your workspace admin to add an API key.'}
        </span>
      </div>
      <div className="flex items-center gap-1.5 shrink-0">
        {isManager && summary.billing_open && (
          <Link
            href={TOP_UP_HREF}
            data-testid="low-credits-billing-link"
            className="rounded-md border border-warning/40 px-2.5 py-1 font-medium text-foreground hover:bg-warning/10"
          >
            {ctaLabel}
          </Link>
        )}
        <button
          type="button"
          aria-label="Dismiss low credits notice"
          data-testid="low-credits-dismiss"
          onClick={() => setDismissedFor(workspaceKey)}
          className="rounded p-0.5 text-muted-foreground hover:text-foreground"
        >
          <X className="h-3.5 w-3.5" aria-hidden />
        </button>
      </div>
    </div>
  )
}
