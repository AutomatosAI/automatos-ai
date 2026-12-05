'use client'

/**
 * PRD-265 US-011 / W2, PRD-293 US-406 — the workspace's plan as it stands, the first card of Billing: one row
 * with the plan's name and price, and, for an owner or admin, "Cancel plan" / "Resume plan" (./cancel-plan.tsx);
 * under it the subscription's state ("Payment failed, Stripe is retrying — update your card", "Ends on …",
 * "Active · renews on …") and a downgrade waiting for the period end (./scheduled-change-notice.tsx). The
 * credits are in the side column (./credits-card.tsx); the card and the invoices in Payment
 * (./payment-section.tsx).
 *
 * Drawn only once the plans have been read: "No plan" means the read said so, never that it failed.
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { BillingPlans } from '@/hooks/use-billing-plans'
import type { BillingSummary } from '@/hooks/use-billing-summary'
import { subscriptionNotice, type NoticeTone } from './billing-format'
import { CancelPlan } from './cancel-plan'
import { CURRENT_PLAN_LINE, CURRENT_PLAN_TITLE, NO_PLAN } from './copy'
import { planPriceLabel } from './plan-copy'
import { ScheduledChangeNotice } from './scheduled-change-notice'

const NOTICE_CLASSES: Readonly<Record<NoticeTone, string>> = {
  ok: 'm-0 text-sm text-foreground',
  warning: 'm-0 rounded-lg border border-warning/30 bg-warning/5 px-3 py-2 text-sm text-warning',
  muted: 'm-0 text-sm text-muted-foreground',
}

interface CurrentPlanCardProps {
  readonly plans: BillingPlans
  /** The credit summary, once read: a second source of the plan's name and renewal date. */
  readonly summary: BillingSummary | undefined
}

/** The plan's display name; the plan's key when the catalogue does not list it; "No plan" when there is none. */
function currentPlanName(plans: BillingPlans, summary: BillingSummary | undefined): string {
  const plan = plans.plans.find((candidate) => candidate.key === plans.current_plan)
  return plan?.name ?? summary?.plan_name ?? plans.current_plan ?? NO_PLAN
}

export function CurrentPlanCard({ plans, summary }: CurrentPlanCardProps) {
  const plan = plans.plans.find((candidate) => candidate.key === plans.current_plan)
  const periodEnd = plans.subscription.current_period_end ?? summary?.renewal_date ?? null
  const notice = subscriptionNotice(plans.subscription, plans.billing_open, periodEnd)

  return (
    <SettingsCard alwaysOpen title={CURRENT_PLAN_TITLE} description={CURRENT_PLAN_LINE} testId="billing-current-plan">
      <SettingRow
        label={currentPlanName(plans, summary)} help={plan ? planPriceLabel(plan) : undefined}
        control={<CancelPlan plans={plans} />} testId="billing-plan-row"
      >
        <p
          data-testid="billing-subscription-notice"
          role={notice.tone === 'warning' ? 'alert' : undefined}
          className={NOTICE_CLASSES[notice.tone]}
        >
          {notice.text}
        </p>
        <ScheduledChangeNotice plans={plans} />
      </SettingRow>
    </SettingsCard>
  )
}
