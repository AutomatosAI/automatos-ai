'use client'

/**
 * PRD-265 US-011 / W2 — "Plans": every plan the API lists, in its order, with the facts-sheet
 * copy (./plan-copy.ts) and the footnote on the trial, the credit unit and, while billing is
 * closed, the beta terms. Choosing a plan opens the section's own payment form (`onChoose`, see
 * ./checkout-panel.tsx); switching the plan of a workspace that already subscribes opens the
 * plan-change preview (./plan-change-dialog.tsx). The browser never leaves the page.
 * PRD-293 US-406: drawn as one card of Billing's main column, under the anchor `#plans` the server's links name.
 */
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { BillingPlan, BillingPlans } from '@/hooks/use-billing-plans'
import { PLANS_ANCHOR, PLANS_LINE, PLANS_TITLE } from './copy'
import { PlanCard } from './plan-card'
import { PlanChangeDialog } from './plan-change-dialog'
import { pickerNote, plansFootnote } from './plan-copy'
import { usePlanSwitch } from './use-plan-switch'

interface PlanPickerProps {
  readonly plans: BillingPlans
  /** The plan named in `?plan=` (Auto's onboarding link), highlighted. */
  readonly highlight: string | null
  readonly trialCredits: number | null | undefined
  /** Open the payment form for a new subscription. */
  readonly onChoose: (plan: BillingPlan) => void
  /** A payment went through: wait for the plan to change. */
  readonly onPaid: () => void
}

export function PlanPicker({ plans, highlight, trialCredits, onChoose, onPaid }: PlanPickerProps) {
  const planSwitch = usePlanSwitch(onPaid)
  const note = pickerNote(plans)

  return (
    <div id={PLANS_ANCHOR}>
      <SettingsCard alwaysOpen title={PLANS_TITLE} description={PLANS_LINE} testId="billing-plans">
        <div className="flex flex-col gap-3 pb-4 pt-3">
          <ul className="m-0 grid list-none gap-3 p-0 sm:grid-cols-2">
            {plans.plans.map((plan) => (
              <PlanCard
                key={plan.key}
                plan={plan}
                plans={plans}
                highlighted={plan.key === highlight}
                disabled={planSwitch.busy}
                onChoose={onChoose}
                onSwitch={planSwitch.open}
              />
            ))}
          </ul>
          {note && <p className="m-0 text-sm text-muted-foreground">{note}</p>}
          <p className="m-0 text-xs text-muted-foreground">{plansFootnote(plans.billing_open, trialCredits)}</p>
        </div>
        <PlanChangeDialog
          target={planSwitch.target}
          preview={planSwitch.preview}
          busy={planSwitch.busy}
          onConfirm={planSwitch.confirm}
          onClose={planSwitch.close}
        />
      </SettingsCard>
    </div>
  )
}
