'use client'

/**
 * PRD-265 W2, PRD-293 US-406 — the Payment card of Billing, for the workspace's owner and admins once it has a
 * billing account: the card on file with "Change card" (./payment-method-card.tsx) and the invoices with their
 * PDFs (./invoices-table.tsx). All of it inside the page; there is no Stripe page to go to.
 */
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { PAYMENT_LINE, PAYMENT_TITLE } from './copy'
import { InvoicesTable } from './invoices-table'
import { PaymentMethodCard } from './payment-method-card'

export function PaymentSection() {
  return (
    <SettingsCard alwaysOpen title={PAYMENT_TITLE} description={PAYMENT_LINE} testId="billing-payment">
      <div className="flex flex-col gap-4 pb-4 pt-3">
        <PaymentMethodCard />
        <InvoicesTable />
      </div>
    </SettingsCard>
  )
}
