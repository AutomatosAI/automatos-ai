'use client'

/**
 * PRD-265 W2, PRD-293 US-406 — the Payment card of Billing, for the workspace's owner and admins once it has a
 * billing account: the card on file with "Change card" (./payment-method-card.tsx) and the invoices with their
 * PDFs (./invoices-table.tsx). All of it inside the page; there is no Stripe page to go to. Closed, it says the card
 * and how many invoices there are, from the same two reads (PRD-315 1.14).
 */
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { useInvoices, usePaymentMethod } from '@/hooks/use-billing-payment'
import { NO_CARD_SUMMARY, PAYMENT_LINE, PAYMENT_TITLE, SUMMARY_SEPARATOR, invoicesSummary } from './copy'
import { INVOICES_FAILED, InvoicesTable } from './invoices-table'
import { CARD_FAILED, PaymentMethodCard, cardLabel } from './payment-method-card'

/** The card, and how many invoices; what has not been read yet is left out, and what could not be read says so. */
function usePaymentSummary(): string {
  const card = usePaymentMethod(true)
  const invoices = useInvoices(true)
  const onFile = card.data ? cardLabel(card.data) : NO_CARD_SUMMARY
  const parts = [
    ...(card.isError ? [CARD_FAILED] : []),
    ...(invoices.isError ? [INVOICES_FAILED] : []),
    ...(card.data !== undefined ? [onFile] : []),
    ...(invoices.data ? [invoicesSummary(invoices.data.length)] : []),
  ]
  return parts.join(SUMMARY_SEPARATOR)
}

export function PaymentSection({ opening }: { readonly opening: CardOpening }) {
  const summary = usePaymentSummary()
  return (
    <SettingsCard title={PAYMENT_TITLE} description={PAYMENT_LINE} summary={summary} testId="billing-payment" {...opening}>
      <div className="flex flex-col gap-4 pb-4 pt-3">
        <PaymentMethodCard />
        <InvoicesTable />
      </div>
    </SettingsCard>
  )
}
