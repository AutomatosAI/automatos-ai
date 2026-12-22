'use client'

import Link from 'next/link'
import { AlertTriangle } from 'lucide-react'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { isWorkPaused, useBillingSummary } from '@/hooks/use-billing-summary'
import { CREDITS_EXHAUSTED_CODE } from '@/lib/credits'
import { settingsSectionHref } from '@/lib/settings/sections'
import { PowerUpCard } from './power-up-card'

/** Where "Top up" goes: Settings → Billing (`/settings/billing`). */
export const TOP_UP_HREF = settingsSectionHref('billing')

const PAUSED_TITLE = 'Your credits are used up'
const PAUSED_BODY =
  "Work on Automatos's AI keys is paused. Add your own AI key to keep going — everything you built stays where it is."
const PAUSED_UPGRADE_BODY =
  "Work on Automatos's AI keys is paused. Upgrade or add your own AI key to keep going — everything you built stays where it is."
const PAUSED_NON_MANAGER_BODY = "Work on Automatos's AI keys is paused for this workspace."
const OWN_KEYS_PLAN_BODY =
  'On the Own keys plan the AI runs on your own keys. Add your Anthropic, OpenAI or OpenRouter key to keep going.'

/**
 * PRD-265 US-008 — the paused state: the workspace's credits cannot pay for one
 * more ask on Automatos's AI keys.
 *
 * The name is kept because `TrialExhaustedBanner` is the theme SDK's public card
 * name (`cards.TrialExhaustedBanner`, lib/theme-sdk/host-cards/chrome.tsx); since
 * PRD-265 the trial is credits in the ledger and the banner is about credits.
 *
 * Renders on either trigger:
 *   1. the billing summary says work is paused and the workspace has no keys of
 *      its own (`isWorkPaused`; a workspace on its own keys keeps working); or
 *   2. `errorCode === 'credits_exhausted'`, the typed code a refused request
 *      returns the instant it is blocked, before the summary catches up.
 *
 * PRD-304 Wave 1: when paid plans are open (`billing_open`), workspace managers
 * see an Upgrade to Pro primary CTA linking to `/settings/billing` with BYOK
 * under a secondary disclosure (expanded automatically on the Own keys plan);
 * non-managers see an admin prompt instead of a billing link they cannot open.
 * The banner itself makes no model call; the only requests reachable from it
 * are the summary GET and the power-up card's credentials POST.
 */
export function TrialExhaustedBanner({ errorCode }: { errorCode?: string | null }) {
  const { data: summary } = useBillingSummary()
  const workspaceCtx = useWorkspaceOptional()
  const role = workspaceCtx?.workspace?.role
  // Fail-open when rendered outside WorkspaceProvider (e.g. standalone Theme SDK) or before
  // workspace.role resolves, matching WorkspaceProvider.canEdit; backend gates enforce role.
  const isManager = !role || role === 'owner' || role === 'admin'

  const paused = isWorkPaused(summary) || errorCode === CREDITS_EXHAUSTED_CODE
  if (!paused) return null

  const ownKeysPlan = summary?.platform_ai === false
  const billingOpen = Boolean(summary?.billing_open)
  const hasActivePaidPlan = Boolean(summary?.renewal_date)
  const bodyCopy = !isManager
    ? PAUSED_NON_MANAGER_BODY
    : ownKeysPlan
      ? OWN_KEYS_PLAN_BODY
      : billingOpen
        ? PAUSED_UPGRADE_BODY
        : PAUSED_BODY

  return (
    <div
      data-testid="trial-exhausted-banner"
      role="status"
      className="bg-warning/5 border border-warning/30 rounded-xl p-4 space-y-3 max-w-md"
    >
      <div className="flex items-center gap-2">
        <AlertTriangle className="w-4 h-4 text-warning shrink-0" />
        <span className="text-sm font-medium text-foreground">{PAUSED_TITLE}</span>
      </div>
      <p className="text-sm text-foreground/80 leading-snug">{bodyCopy}</p>
      {!isManager ? (
        <p data-testid="trial-exhausted-admin-note" className="text-xs text-muted-foreground">
          {billingOpen
            ? 'Ask your workspace admin to upgrade, top up credits, or add an API key.'
            : 'Ask your workspace admin to add an API key to keep going.'}
        </p>
      ) : billingOpen ? (
        <>
          <Link
            href={TOP_UP_HREF}
            data-testid="trial-exhausted-top-up"
            className="inline-flex items-center rounded-md bg-primary px-3.5 py-2 text-xs font-medium text-primary-foreground hover:bg-primary/90 transition-colors"
          >
            {hasActivePaidPlan ? 'Top up credits' : 'Upgrade to Pro'}
          </Link>
          <details open={ownKeysPlan} data-testid="trial-exhausted-byok-disclosure" className="pt-1">
            <summary className="cursor-pointer text-xs text-muted-foreground hover:text-foreground">
              Or bring your own API key
            </summary>
            <div className="pt-2">
              <PowerUpCard embedded />
            </div>
          </details>
        </>
      ) : (
        /* The credentials card is the way out when paid plans are not open; works with no model call. */
        <PowerUpCard embedded />
      )}
    </div>
  )
}
