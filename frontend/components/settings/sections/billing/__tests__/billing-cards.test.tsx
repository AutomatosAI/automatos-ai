/**
 * PRD-315 1.10, 1.14 — Billing's cards that open and close.
 *
 * - The current plan is always open; Plans, Payment and the Credit ledger start closed and say what they hold,
 *   from the reads the section already makes.
 * - `?plan=` opens Plans; a failed payment opens Payment, whatever was chosen before; Open all is drawn only
 *   when there is more than one card to open.
 * - The section comes back as it was left. The invoices show the first few, then Show more.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import type { Invoice } from '@/hooks/use-billing-payment'
import type { BillingPlans } from '@/hooks/use-billing-plans'
import {
  BETA_MEMBER, CARD, INVOICES, OPEN_PRO_ACTIVE, OPEN_PRO_PAST_DUE, SUMMARY, answerBillingReads, ledgerPage, renderWithClient,
} from './billing-fixtures'

const { requestMock, nav } = vi.hoisted(() => ({ requestMock: vi.fn(), nav: { search: '' } }))

vi.mock('@/lib/api-client', () => ({ apiClient: { request: requestMock, post: vi.fn(), requestBlob: vi.fn() } }))
vi.mock('@/lib/auth-edition', () => ({ isSaaS: true, isLocal: false }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(nav.search),
  usePathname: () => '/settings/billing',
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }))
vi.mock('@stripe/stripe-js/pure', async () => (await import('./stripe-mocks')).stripeJsModule)
vi.mock('@stripe/react-stripe-js', async () => (await import('./stripe-mocks')).reactStripeModule)
vi.mock('@stripe/react-stripe-js/checkout', async () => (await import('./stripe-mocks')).checkoutModule)

import { BillingSection } from '../billing-section'
import { INVOICES_FAILED, INVOICES_SHOWN } from '../invoices-table'

const MOVEMENTS = 60
const NEXT_PERIOD_END = '2026-12-23T10:00:00+00:00'
const MANY_INVOICES: Invoice[] = Array.from({ length: 12 }, (_, index) => ({ ...INVOICES[0], id: `in_${index}`, number: `ABCD-${index}` }))

function show(plans: BillingPlans, invoices: Invoice[] = INVOICES) {
  requestMock.mockImplementation(
    answerBillingReads({ plans, summary: SUMMARY, ledger: async (page) => ledgerPage(page, MOVEMENTS), card: CARD, invoices }),
  )
  return renderWithClient(<BillingSection isOperator={false} readOnly={false} />)
}

const header = (card: string) => within(screen.getByTestId(card)).getAllByRole('button')[0]
const summaryOf = (card: string) => within(screen.getByTestId(card)).getByTestId('card-summary')
const isOpen = (card: string) => header(card).getAttribute('aria-expanded') === 'true'

beforeEach(() => {
  window.localStorage.clear()
  nav.search = ''
  requestMock.mockReset()
})
afterEach(() => cleanup())

describe('Billing folds what is not the current plan (PRD-315 1.14)', () => {
  it('starts with the current plan open and the rest closed, each saying what it holds', async () => {
    show(OPEN_PRO_ACTIVE)
    expect(await screen.findByRole('button', { name: 'Cancel plan' })).toBeInTheDocument()
    expect(['billing-plans', 'billing-payment', 'billing-ledger'].map(isOpen)).toEqual([false, false, false])
    expect(summaryOf('billing-plans')).toHaveTextContent('You are on Pro. 4 plans')
    await waitFor(() => expect(summaryOf('billing-payment')).toHaveTextContent('Visa •••• 4242 · expires 12/2028 · 2 invoices'))
    await waitFor(() => expect(summaryOf('billing-ledger')).toHaveTextContent('60 movements'))
  })

  it('asks for each thing once, open or closed', async () => {
    show(OPEN_PRO_ACTIVE)
    await screen.findByTestId('billing-plans')
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    await screen.findByText('Page 1 of 3')
    const asked = requestMock.mock.calls.map(([path]) => String(path))
    expect(new Set(asked).size).toBe(asked.length)
  })

  it('comes back as it was left (PRD-315 1.10)', async () => {
    const { unmount } = show(OPEN_PRO_ACTIVE)
    await screen.findByTestId('billing-ledger')
    fireEvent.click(header('billing-ledger'))
    unmount()
    show(OPEN_PRO_ACTIVE)
    await screen.findByTestId('billing-ledger')
    expect(['billing-plans', 'billing-payment', 'billing-ledger'].map(isOpen)).toEqual([false, false, true])
  })

  it('a link that names a plan opens Plans', async () => {
    nav.search = 'plan=pro'
    show(OPEN_PRO_ACTIVE)
    await waitFor(() => expect(isOpen('billing-plans')).toBe(true))
    expect(screen.getByTestId('billing-plan-pro')).toBeVisible()
    expect(isOpen('billing-payment')).toBe(false)
  })

  it('a failed payment opens Payment, even when it was closed before', async () => {
    const { unmount } = show(OPEN_PRO_ACTIVE)
    await screen.findByTestId('billing-payment')
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    unmount()
    show(OPEN_PRO_PAST_DUE)
    expect(await screen.findByRole('button', { name: 'Change card' })).toBeInTheDocument()
    expect(isOpen('billing-payment')).toBe(true)
    expect(isOpen('billing-plans')).toBe(false)
  })

  it('a later failure opens Payment again, after this one was closed', async () => {
    const first = show(OPEN_PRO_PAST_DUE)
    await screen.findByTestId('billing-payment')
    fireEvent.click(header('billing-payment'))
    first.unmount()
    const again = show(OPEN_PRO_PAST_DUE)
    await screen.findByTestId('billing-payment')
    expect(isOpen('billing-payment')).toBe(false)
    again.unmount()
    show({ ...OPEN_PRO_PAST_DUE, subscription: { ...OPEN_PRO_PAST_DUE.subscription, current_period_end: NEXT_PERIOD_END } })
    await screen.findByTestId('billing-payment')
    expect(isOpen('billing-payment')).toBe(true)
  })

  it('says on the closed Payment card that the invoices could not be read', async () => {
    const answers = answerBillingReads({
      plans: OPEN_PRO_ACTIVE, summary: SUMMARY, ledger: async (page) => ledgerPage(page, MOVEMENTS), card: CARD, invoices: INVOICES,
    })
    requestMock.mockImplementation((path: string) => (String(path).includes('invoices') ? Promise.reject(new Error('busy')) : answers(path)))
    renderWithClient(<BillingSection isOperator={false} readOnly={false} />)
    await screen.findByTestId('billing-payment')
    await waitFor(() => expect(summaryOf('billing-payment')).toHaveTextContent(INVOICES_FAILED))
    expect(summaryOf('billing-payment')).toHaveTextContent('Visa •••• 4242')
  })

  it('draws no Open all for a person with one card to open', async () => {
    show(BETA_MEMBER)
    await screen.findByTestId('billing-plans')
    expect(screen.queryByRole('button', { name: 'Open all' })).toBeNull()
    fireEvent.click(header('billing-plans'))
    expect(screen.getByTestId('billing-plan-pro')).toBeVisible()
  })
})

describe('the invoices show the first few (PRD-315 1.14)', () => {
  it('then Show more with how many there are, until every one shows', async () => {
    show(OPEN_PRO_ACTIVE, MANY_INVOICES)
    await screen.findByTestId('billing-payment')
    fireEvent.click(header('billing-payment'))
    const rows = () => screen.getAllByRole('button', { name: /^Download PDF of invoice/ })
    await waitFor(() => expect(rows()).toHaveLength(INVOICES_SHOWN))
    expect(screen.getByTestId('billing-invoices-more')).toHaveTextContent('5 of 12 shown')
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(rows()).toHaveLength(MANY_INVOICES.length)
    expect(screen.queryByTestId('billing-invoices-more')).toBeNull()
  })
})
