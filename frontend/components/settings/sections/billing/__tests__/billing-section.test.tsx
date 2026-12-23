/**
 * PRD-265 US-011 / W2, PRD-293 US-406 — Settings → Billing on the section frame, in each state the API can put
 * it in.
 *
 * - the plans read out: the loading words; failed: the failed card with Retry, and no plan, no "No plan", no
 *   button and no Save bar; Retry reads again; nothing here ever draws a Save bar;
 * - the credit summary failed: the Credits card says so, with Retry, while the plan still shows;
 * - no plan, a plan renewing, a cancelled plan, credits low;
 * - read-only: prices and states as text, no button, no card, no ledger;
 * - beta, ordinary member: the facts-sheet beta copy, no credit amounts, no buttons, no ledger;
 * - beta, platform admin: buttons for Own keys and Pro, Business offers contact only;
 * - Business offered by a platform admin: buyable here, "Offered to you until <date>";
 * - billing open, a Pro subscriber who cancelled: "Ends on <date>", "Current plan" disabled,
 *   monthly credits per plan, no beta sentences, Resume plan, the Payment section and Buy a
 *   top-up; there is no "Manage payment" (no Stripe portal) anywhere;
 * - billing open, renewal failed: the payment-failed notice;
 * - `?plan=` highlights that plan; the balance by bucket and the paused state.
 *
 * A real QueryClient; apiClient, the edition flag, the router, sonner and Stripe's modules are
 * stand-ins.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import { formatAbsoluteDate } from '@/lib/format-relative'
import type { BillingPlans } from '@/hooks/use-billing-plans'
import type { BillingSummary } from '@/hooks/use-billing-summary'
import {
  BETA_ADMIN,
  BETA_ADMIN_OFFERED,
  BETA_MEMBER,
  OFFER_EXPIRED,
  OFFER_UNTIL,
  OPEN_PRO_ACTIVE,
  OPEN_PRO_CANCELLING,
  OPEN_PRO_PAST_DUE,
  PAUSED_SUMMARY,
  PERIOD_END,
  SUMMARY,
  actionButtons,
  answerBillingReads,
  leaveCardsOpen,
  ledgerPage,
  renderWithClient,
} from './billing-fixtures'

const { requestMock, postMock, nav, toastMock } = vi.hoisted(() => ({
  requestMock: vi.fn(),
  postMock: vi.fn(),
  nav: { search: 'tab=billing', replace: vi.fn() },
  toastMock: { success: vi.fn(), error: vi.fn(), info: vi.fn() },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: { request: requestMock, post: postMock, requestBlob: vi.fn() } }))
vi.mock('@/lib/auth-edition', () => ({ isSaaS: true, isLocal: false }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: nav.replace, push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(nav.search),
  usePathname: () => '/settings',
}))
vi.mock('sonner', () => ({ toast: toastMock }))
vi.mock('@stripe/stripe-js/pure', async () => (await import('./stripe-mocks')).stripeJsModule)
vi.mock('@stripe/react-stripe-js', async () => (await import('./stripe-mocks')).reactStripeModule)
vi.mock('@stripe/react-stripe-js/checkout', async () => (await import('./stripe-mocks')).checkoutModule)

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { BillingSection } from '../billing-section'
import { CONTACT_URL } from '../plan-copy'
import { CANCELLED_NOTICE, NO_SUBSCRIPTION_NOTICE, PAST_DUE_NOTICE } from '../billing-format'
import { LOW_NOTE } from '../credit-balance'
import { PLANS_ANCHOR } from '../copy'

function serve(plans: BillingPlans, summary: BillingSummary = SUMMARY) {
  requestMock.mockImplementation(answerBillingReads({ plans, summary, ledger: async (page) => ledgerPage(page) }))
}

function renderBilling(readOnly = false) {
  return renderWithClient(<BillingSection isOperator={false} readOnly={readOnly} />)
}

/** The plans read fails until `recover` is called; every other read answers. */
function failPlansRead() {
  let failing = true
  const answer = answerBillingReads({ plans: OPEN_PRO_ACTIVE, summary: SUMMARY, ledger: async (page) => ledgerPage(page) })
  requestMock.mockImplementation(async (path: string) => {
    if (failing && path.startsWith('/api/v1/billing/plans')) throw new Error('offline')
    return answer(path)
  })
  return { recover: () => { failing = false } }
}

const plansAsked = () => requestMock.mock.calls.filter(([path]) => String(path).startsWith('/api/v1/billing/plans')).length

const planCard = (key: string) => screen.getByTestId(`billing-plan-${key}`)
const ledgerWasAsked = () => requestMock.mock.calls.some(([path]) => String(path).startsWith('/api/v1/billing/ledger'))

beforeEach(() => {
  window.localStorage.clear()
  leaveCardsOpen()
  nav.search = 'tab=billing'
  nav.replace.mockReset()
  requestMock.mockReset()
  postMock.mockReset()
})

afterEach(() => cleanup())

describe('the Billing section (PRD-265 US-011)', () => {
  it('beta, ordinary member: the beta copy, no credit amounts, no buttons and no ledger', async () => {
    serve(BETA_MEMBER)
    renderBilling()

    expect(await screen.findByTestId('billing-plan-pro')).toBeInTheDocument()
    expect(actionButtons()).toHaveLength(0)
    expect(screen.getByText(/Beta pricing: not charged until billing opens\. During the beta every plan runs on the trial/)).toBeInTheDocument()
    expect(within(planCard('business')).getByText(/By invite during the beta: contact Automatos\./)).toBeInTheDocument()
    expect(screen.queryByText(/credits a month included/)).toBeNull()
    expect(screen.queryByTestId('billing-top-up')).toBeNull()
    expect(screen.queryByTestId('billing-ledger')).toBeNull()
    expect(ledgerWasAsked()).toBe(false)
    for (const key of ['business', 'enterprise']) {
      expect(within(planCard(key)).getByRole('link', { name: 'Contact Automatos' })).toHaveAttribute('href', CONTACT_URL)
    }
  })

  it('beta, platform admin: checkout buttons for Own keys and Pro; Business offers contact, never checkout', async () => {
    serve(BETA_ADMIN)
    renderBilling()

    expect(await screen.findByRole('button', { name: 'Choose Own keys' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Choose Pro' })).toBeEnabled()
    expect(within(planCard('business')).queryByRole('button')).toBeNull()
    expect(within(planCard('business')).getByRole('link', { name: 'Contact Automatos' })).toBeInTheDocument()
    expect(within(planCard('enterprise')).getByText('Coming soon', { selector: 'p' })).toBeInTheDocument()
    // Still the beta copy, still no credit amounts.
    expect(screen.getByText(/Beta pricing: not charged until billing opens\. During the beta/)).toBeInTheDocument()
    expect(screen.queryByText(/credits a month included/)).toBeNull()
    // The top-up card explains; there is nothing to top up without a subscription.
    expect(screen.getByTestId('billing-top-up')).toHaveTextContent('1,000 credits for $10, valid 12 months')
    expect(screen.getByTestId('billing-top-up')).toHaveTextContent('Top-ups need an active Pro or Business subscription.')
    expect(screen.queryByRole('button', { name: 'Buy a top-up' })).toBeNull()
    // No billing account yet: no card or invoices to show.
    expect(screen.queryByTestId('billing-payment')).toBeNull()
    expect(await screen.findByTestId('billing-ledger-table')).toBeInTheDocument()
  })

  it('Business offered by a platform admin: buyable here, and says until when', async () => {
    serve(BETA_ADMIN_OFFERED)
    renderBilling()

    const business = await screen.findByTestId('billing-plan-business')
    expect(within(business).getByRole('button', { name: 'Choose Business' })).toBeEnabled()
    expect(within(business).getByText(`Offered to you until ${formatAbsoluteDate(OFFER_UNTIL)}.`)).toBeInTheDocument()
    expect(within(business).queryByRole('link', { name: 'Contact Automatos' })).toBeNull()
    expect(within(business).queryByText(/By invite/)).toBeNull()
  })

  it('an offer that has run out: Business is contact-only again', async () => {
    serve({ ...BETA_ADMIN_OFFERED, business_offer_until: OFFER_EXPIRED })
    renderBilling()

    const business = await screen.findByTestId('billing-plan-business')
    expect(within(business).queryByRole('button')).toBeNull()
    expect(within(business).getByRole('link', { name: 'Contact Automatos' })).toBeInTheDocument()
    expect(within(business).queryByText(/Offered to you/)).toBeNull()
  })

  it('billing open, Pro subscriber who cancelled: ends on the date, current plan disabled, credits per plan', async () => {
    serve(OPEN_PRO_CANCELLING, { ...SUMMARY, plan: 'pro', plan_name: 'Pro', billing_open: true, price_label: null })
    renderBilling()

    expect(await screen.findByTestId('billing-subscription-notice')).toHaveTextContent(`Ends on ${formatAbsoluteDate(PERIOD_END)}.`)
    expect(screen.getByRole('button', { name: 'Current plan' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Switch to Own keys' })).toBeEnabled()
    expect(within(planCard('pro')).getByText('2,000 credits a month included.')).toBeInTheDocument()
    expect(within(planCard('business')).getByText('8,000 credits a month included.')).toBeInTheDocument()
    expect(within(planCard('business')).getByText(/By invite: contact Automatos\./)).toBeInTheDocument()
    expect(screen.queryByText(/Beta pricing/)).toBeNull()
    expect(screen.getByText(/A credit is one US cent of AI usage at Automatos prices\./)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Manage payment' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Resume plan' })).toBeEnabled()
    expect(screen.getByTestId('billing-payment')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Buy a top-up' })).toBeEnabled()
    expect(within(screen.getByTestId('billing-current-plan')).getByText('Pro')).toBeInTheDocument()
    expect(within(screen.getByTestId('billing-current-plan')).getByText('$29 a month')).toBeInTheDocument()
  })

  it('billing open, renewal failed: says the payment failed and Stripe is retrying', async () => {
    serve(OPEN_PRO_PAST_DUE)
    renderBilling()

    const notice = await screen.findByTestId('billing-subscription-notice')
    expect(notice).toHaveTextContent(PAST_DUE_NOTICE)
    expect(notice).toHaveAttribute('role', 'alert')
    // "Update your card": the card form is right here in the tab.
    expect(await screen.findByRole('button', { name: /Change card|Add a card/ })).toBeInTheDocument()
  })

  it('billing open, a member who cannot manage: no buttons, and says who can', async () => {
    serve({ ...OPEN_PRO_CANCELLING, can_manage: false })
    renderBilling()

    expect(await screen.findAllByText('Only a workspace owner or admin can change the plan or buy credits.')).not.toHaveLength(0)
    expect(actionButtons()).toHaveLength(0)
    expect(ledgerWasAsked()).toBe(false)
  })

  it('highlights the plan named in ?plan= (Auto\'s onboarding link)', async () => {
    nav.search = 'tab=billing&plan=pro'
    serve(BETA_ADMIN)
    renderBilling()

    expect(await screen.findByTestId('billing-plan-pro')).toHaveAttribute('data-highlighted', 'true')
    expect(planCard('basic')).not.toHaveAttribute('data-highlighted')
    expect(planCard('business')).not.toHaveAttribute('data-highlighted')
  })

  it('shows the credits by bucket, the credit unit, and the paused state', async () => {
    serve(BETA_MEMBER, { ...PAUSED_SUMMARY, balance: { trial: 0, monthly: 0, topup: 0, spendable: 0 } })
    renderBilling()

    const balance = await screen.findByTestId('billing-credit-balance')
    expect(balance).toHaveTextContent('0 credits to spend')
    expect(within(balance).getByText('Trial')).toBeInTheDocument()
    expect(within(balance).getByText('Monthly')).toBeInTheDocument()
    expect(within(balance).getByText('Top-up')).toBeInTheDocument()
    expect(within(balance).getByRole('status')).toHaveTextContent("Work on Automatos's AI keys is paused")
    expect(balance).toHaveTextContent('1 credit = 1 US cent of AI usage.')
  })

})

describe('Settings → Billing on the section frame (PRD-293 US-406)', () => {
  it('says it is loading while the plans are read, and draws no plan meanwhile', async () => {
    requestMock.mockImplementation(() => new Promise(() => undefined))
    renderBilling()

    expect(screen.getByText('Loading Billing…')).toBeInTheDocument()
    expect(screen.queryByTestId('billing-current-plan')).toBeNull()
    expect(screen.queryByText('No plan')).toBeNull()
  })

  it('a failed read: the failed card with Retry, and no plan, no button and no Save bar; Retry reads again', async () => {
    const plans = failPlansRead()
    renderBilling()

    expect(await screen.findByText('Billing did not load')).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('Nothing was changed. Your plan, your credits and your payments stay as they are.')
    expect(screen.queryByText('No plan')).toBeNull()
    expect(screen.queryByText(NO_SUBSCRIPTION_NOTICE)).toBeNull()
    expect(screen.queryByTestId('billing-current-plan')).toBeNull()
    expect(screen.queryByTestId('billing-plans')).toBeNull()
    expect(screen.queryByTestId('billing-credits')).toBeNull()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
    expect(screen.getAllByRole('button').map((button) => button.textContent)).toEqual(['Retry'])
    const askedBefore = plansAsked()

    plans.recover()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    expect(await screen.findByTestId('billing-current-plan')).toHaveTextContent('Pro')
    expect(plansAsked()).toBeGreaterThan(askedBefore)
    expect(screen.queryByText('Billing did not load')).toBeNull()
  })

  it('a workspace with no plan says so in words, from a read that answered', async () => {
    serve({ ...BETA_ADMIN, current_plan: null }, { ...SUMMARY, plan: null, plan_name: null })
    renderBilling()

    const current = await screen.findByTestId('billing-current-plan')
    expect(current).toHaveTextContent('No plan')
    expect(screen.getByTestId('billing-subscription-notice')).toHaveTextContent('Beta pricing: not charged until billing opens.')
  })

  it('billing open with no subscription: "No paid plan yet."', async () => {
    serve({ ...OPEN_PRO_ACTIVE, current_plan: 'basic', subscription: { ...OPEN_PRO_ACTIVE.subscription, status: null, current_period_end: null } })
    renderBilling()

    expect(await screen.findByTestId('billing-subscription-notice')).toHaveTextContent(NO_SUBSCRIPTION_NOTICE)
  })

  it('a plan renewing as usual: active, the renewal date, and Cancel plan', async () => {
    serve(OPEN_PRO_ACTIVE)
    renderBilling()

    const notice = await screen.findByTestId('billing-subscription-notice')
    expect(notice).toHaveTextContent(`Active · renews on ${formatAbsoluteDate(PERIOD_END)}.`)
    expect(notice).not.toHaveAttribute('role')
    expect(within(screen.getByTestId('billing-current-plan')).getByRole('button', { name: 'Cancel plan' })).toBeEnabled()
  })

  it('a cancelled plan: "Cancelled.", and nothing to cancel or resume', async () => {
    serve({ ...OPEN_PRO_ACTIVE, subscription: { ...OPEN_PRO_ACTIVE.subscription, status: 'canceled' } })
    renderBilling()

    expect(await screen.findByTestId('billing-subscription-notice')).toHaveTextContent(CANCELLED_NOTICE)
    expect(within(screen.getByTestId('billing-current-plan')).queryByRole('button')).toBeNull()
  })

  it('credits low: the Credits card says so', async () => {
    serve(OPEN_PRO_ACTIVE, { ...SUMMARY, low: true })
    renderBilling()

    const credits = await screen.findByTestId('billing-credits')
    expect(await within(credits).findByRole('status')).toHaveTextContent(LOW_NOTE)
  })

  it('the credit summary failed: the Credits card says so with Retry, never as an empty balance; the plan still shows', async () => {
    let summaryFails = true
    const answer = answerBillingReads({ plans: OPEN_PRO_ACTIVE, summary: SUMMARY, ledger: async (page) => ledgerPage(page) })
    requestMock.mockImplementation(async (path: string) => {
      if (summaryFails && path.startsWith('/api/v1/billing/summary')) throw new Error('offline')
      return answer(path)
    })
    renderBilling()

    const failed = await screen.findByTestId('billing-credits-failed')
    expect(failed).toHaveTextContent('Credits did not load. Nothing was changed.')
    expect(screen.queryByTestId('billing-credit-balance')).toBeNull()
    expect(within(screen.getByTestId('billing-current-plan')).getByText('Pro')).toBeInTheDocument()

    summaryFails = false
    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }))

    expect(await screen.findByTestId('billing-credit-balance')).toHaveTextContent('420 credits to spend')
  })

  it('read-only: prices and states as text, and no button, card, ledger or Save bar', async () => {
    serve(OPEN_PRO_ACTIVE)
    renderBilling(true)

    expect(await screen.findByTestId('billing-subscription-notice')).toHaveTextContent(`Active · renews on ${formatAbsoluteDate(PERIOD_END)}.`)
    expect(within(planCard('pro')).getByText('$29 a month')).toBeInTheDocument()
    expect(actionButtons()).toHaveLength(0)
    expect(screen.queryByTestId('billing-payment')).toBeNull()
    expect(screen.queryByTestId('billing-ledger')).toBeNull()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
    expect(ledgerWasAsked()).toBe(false)
  })

  it('the plans sit under the anchor #plans, the address the server sends for them', async () => {
    serve(OPEN_PRO_ACTIVE)
    renderBilling()

    const plans = await screen.findByTestId('billing-plans')
    expect(plans.closest(`#${PLANS_ANCHOR}`)).not.toBeNull()
    expect(document.querySelectorAll(`#${PLANS_ANCHOR}`)).toHaveLength(1)
    expect(PLANS_ANCHOR).toBe('plans')
  })

  it('an owner with every action: still no Save bar, since every action does one thing', async () => {
    serve(OPEN_PRO_ACTIVE)
    renderBilling()

    expect(await screen.findByRole('button', { name: 'Buy a top-up' })).toBeEnabled()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })
})
