'use client'

/**
 * PRD-315 1.14 — Billing's cards that open and close: Plans, Payment and the Credit ledger, for whoever has them.
 * The current plan is always open and is not one of them. They start closed, each saying what it holds, and come
 * back as they were left (PRD-315 1.10), with two exceptions:
 *
 * - `?plan=<key>` (a link that names a plan) opens Plans, where the plan is highlighted.
 * - While a payment has failed, Payment starts open: the current plan says "update your card", and the card is
 *   there. It is a card of its own in memory, one per period, so a failed payment opens it whatever was chosen
 *   before, for the plan's other cards or for an earlier failure.
 */
import { useEffect, useMemo, useRef } from 'react'

import { useCardState } from '@/components/settings/parts/use-card-state'
import type { CardOpening, CardState, CardsStart } from '@/components/settings/parts/use-card-state'
import type { BillingPlans } from '@/hooks/use-billing-plans'
import { isPastDue } from './billing-format'

const KEPT_AS = 'settings.billing'
const PLANS_CARD = 'plans'
const PAYMENT_CARD = 'payment'
const PAYMENT_FAILED_PREFIX = 'payment:failed:'
const LEDGER_CARD = 'ledger'

function startOf(cardId: string): CardsStart {
  return cardId.startsWith(PAYMENT_FAILED_PREFIX) ? 'open' : 'closed'
}

export interface BillingCards {
  readonly all: CardState
  /** More than one card opens and closes: Open all and Close all have something to do. */
  readonly many: boolean
  readonly plans: CardOpening
  /** Null when this person or this workspace has no such card. */
  readonly payment: CardOpening | null
  readonly ledger: CardOpening | null
}

export function useBillingCards(plans: BillingPlans, namedPlan: string | null): BillingCards {
  const { can_manage: manages, subscription } = plans
  const paymentId = isPastDue(subscription) ? `${PAYMENT_FAILED_PREFIX}${subscription.current_period_end ?? ''}` : PAYMENT_CARD
  const hasPayment = manages && subscription.has_billing_account
  const ids = useMemo(
    () => [PLANS_CARD, ...(hasPayment ? [paymentId] : []), ...(manages ? [LEDGER_CARD] : [])],
    [hasPayment, paymentId, manages],
  )
  const all = useCardState(ids, startOf, KEPT_AS)
  const openPlans = useRef(() => {})
  openPlans.current = () => all.setOpen(PLANS_CARD, true)
  useEffect(() => {
    if (namedPlan) openPlans.current()
  }, [namedPlan])
  return {
    all,
    many: ids.length > 1,
    plans: all.bind(PLANS_CARD),
    payment: hasPayment ? all.bind(paymentId) : null,
    ledger: manages ? all.bind(LEDGER_CARD) : null,
  }
}
