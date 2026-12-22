'use client'

/**
 * PRD-293 US-406 — Settings → Billing (Workspace; the hosted edition; owners and admins only, D29), on the
 * section frame. PRD-265 owns everything inside it; this file is its frame.
 *
 * The first read is `GET /api/v1/billing/plans` (useBillingPlans): while it is out the frame shows the loading
 * shape; when it fails, the failed card with Retry, and no plan, no price and no button at all, so a failed read
 * never looks like "No plan". The credit summary (useBillingSummary, shared with the header's balance) is read
 * beside it and says its own loading and failed states in the Credits card. Nothing here is saved with a section
 * Save: every action is a button that does one thing, so the frame draws no Save bar and never asks before
 * leaving.
 *
 * Main column: the current plan (./current-plan-card.tsx), the payment form while a plan or a top-up is being
 * bought (./checkout-panel.tsx), then the cards that open and close (./use-billing-cards.ts): the plans
 * (./plan-picker.tsx), the card and the invoices once the workspace has a billing account (./payment-section.tsx)
 * and the credit ledger (./ledger-section.tsx), both for an owner or admin. Side column: the credits by bucket (./credits-card.tsx) and the top-up, once billing is open or for
 * a platform admin testing before then (./top-up-card.tsx).
 *
 * Every payment happens in this page through Stripe's fields; no Stripe page is opened. After a payment the
 * section asks for the billing reads again until the plan and the credits change (hooks/use-billing-settle.ts);
 * `?checkout=return` is handled once (./use-checkout-return.ts) and `?plan=` highlights a plan.
 */
import { useState } from 'react'
import { useSearchParams } from 'next/navigation'

import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import { OpenCloseAll } from '@/components/settings/parts/settings-card'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { CheckoutRequest } from '@/hooks/use-billing-actions'
import { useBillingPlans, type BillingPlans } from '@/hooks/use-billing-plans'
import { useBillingSettle } from '@/hooks/use-billing-settle'
import { useBillingSummary, type BillingSummary } from '@/hooks/use-billing-summary'
import { CheckoutPanel, checkoutKey } from './checkout-panel'
import { FAILED_DETAIL, PLAN_PARAM } from './copy'
import { CreditsCard, type SummaryRead } from './credits-card'
import { CurrentPlanCard } from './current-plan-card'
import { LedgerSection } from './ledger-section'
import { PaymentSection } from './payment-section'
import { PlanPicker } from './plan-picker'
import { TopUpCard } from './top-up-card'
import { useBillingCards } from './use-billing-cards'
import { useCheckoutReturn } from './use-checkout-return'

const LOADING_CARDS: LoadingCards = { main: 3, side: 2 }

/**
 * What this person may do, as the plans read says it. A person who may only read the section (D29 keeps Billing
 * with managers, so this is a guard) is drawn as one the server says cannot manage: every price and state as
 * text, and no button that would buy, change or cancel, and neither the card nor the ledger.
 */
function billingViewOf(plans: BillingPlans, readOnly: boolean): BillingPlans {
  return readOnly ? { ...plans, can_manage: false, checkout_available: false } : plans
}

interface MainProps {
  readonly plans: BillingPlans
  readonly summary: BillingSummary | undefined
  readonly checkout: CheckoutRequest | null
  readonly onCheckout: (request: CheckoutRequest | null) => void
  readonly onPaid: () => void
}

function BillingMain({ plans, summary, checkout, onCheckout, onPaid }: MainProps) {
  const highlight = useSearchParams()?.get(PLAN_PARAM) ?? null
  const cards = useBillingCards(plans, highlight)
  return (
    <>
      <CurrentPlanCard plans={plans} summary={summary} />
      {checkout && (
        <CheckoutPanel
          key={checkoutKey(checkout)} request={checkout} plans={plans} onPaid={onPaid} onClose={() => onCheckout(null)}
        />
      )}
      {cards.many && <OpenCloseAll cards={cards.all} />}
      <PlanPicker
        plans={plans} highlight={highlight} trialCredits={summary?.trial_credits} opening={cards.plans}
        onChoose={(plan) => onCheckout({ kind: 'plan', plan: plan.key })} onPaid={onPaid}
      />
      {cards.payment && <PaymentSection opening={cards.payment} />}
      {cards.ledger && <LedgerSection opening={cards.ledger} />}
    </>
  )
}

interface SideProps {
  readonly plans: BillingPlans
  readonly summary: SummaryRead
  readonly onCheckout: (request: CheckoutRequest) => void
}

function BillingSide({ plans, summary, onCheckout }: SideProps) {
  return (
    <>
      <CreditsCard summary={summary} billingOpen={plans.billing_open} />
      {(plans.billing_open || plans.checkout_available) && (
        <TopUpCard plans={plans} onBuy={() => onCheckout({ kind: 'topup' })} />
      )}
    </>
  )
}

export function BillingSection({ readOnly }: SectionBodyProps) {
  const settle = useBillingSettle()
  useCheckoutReturn(settle.start)
  const read = useBillingPlans()
  const summary = useBillingSummary()
  const [checkout, setCheckout] = useState<CheckoutRequest | null>(null)
  const plans = read.data ? billingViewOf(read.data, readOnly) : undefined
  return (
    <SectionFrame
      section="billing" readOnly={readOnly} read={sectionReadOf([read], FAILED_DETAIL)} loadingCards={LOADING_CARDS}
      main={plans ? (
        <BillingMain plans={plans} summary={summary.data} checkout={checkout} onCheckout={setCheckout} onPaid={settle.start} />
      ) : null}
      side={plans ? <BillingSide plans={plans} summary={summary} onCheckout={setCheckout} /> : null}
    />
  )
}
