/**
 * PRD-293 US-406 — the words of Settings → Billing's frame: its cards' titles and lines, and what it says while
 * a read is out or has failed. The words about plans, prices and payments stay with the pieces that draw them
 * (./plan-copy.ts, ./billing-format.ts).
 */
import { NOTHING_CHANGED, didNotLoad, loadingWords } from '@/components/shared/page/page-copy'

/** `?plan=<key>` highlights a plan (Auto's onboarding link). */
export const PLAN_PARAM = 'plan'

/** `/settings/billing#plans` opens at the plans (the server builds that address). */
export const PLANS_ANCHOR = 'plans'

/** What keeps working while the plans could not be read. */
export const FAILED_DETAIL = 'Your plan, your credits and your payments stay as they are.'

export const CURRENT_PLAN_TITLE = 'Current plan'
export const CURRENT_PLAN_LINE = 'The plan this workspace is on, and the state of its subscription.'
/** The plans read says the workspace is on no plan. Never drawn for a read that failed. */
export const NO_PLAN = 'No plan'

export const PLANS_TITLE = 'Plans'
export const PLANS_LINE = 'Every plan, and what this workspace can do about each. You pay here, in this page.'

/** The closed card's line: "You are on Pro. 4 plans". */
export function plansSummary(current: string | null, count: number): string {
  const plans = count === 1 ? '1 plan' : `${count} plans`
  return current ? `You are on ${current}. ${plans}` : plans
}

export const PAYMENT_TITLE = 'Payment'
export const PAYMENT_LINE = 'The card this workspace pays with, and its invoices.'

/** Between the parts of a closed card's line. */
export const SUMMARY_SEPARATOR = ' · '
export const NO_CARD_SUMMARY = 'No card on file'
export function invoicesSummary(count: number): string {
  if (count === 0) return 'No invoices yet'
  return count === 1 ? '1 invoice' : `${count} invoices`
}

export const LEDGER_TITLE = 'Credit ledger'
export function movementsSummary(count: number): string {
  if (count === 0) return 'No movements yet'
  return count === 1 ? '1 movement' : `${count} movements`
}

export const CREDITS_TITLE = 'Credits'
export const CREDITS_LOADING = loadingWords(CREDITS_TITLE)
/** "Credits did not load. Nothing was changed." */
export const CREDITS_FAILED = `${didNotLoad(CREDITS_TITLE)}. ${NOTHING_CHANGED}`

export const TOP_UP_TITLE = 'Top-up'
