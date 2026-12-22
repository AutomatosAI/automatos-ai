'use client'

/**
 * PRD-293 US-406 — the Credits card in Billing's side column: the workspace's credits by bucket, what can be
 * spent now, and the low or paused state (./credit-balance.tsx), from the credit summary the header's balance
 * shares (useBillingSummary). The summary is read beside the plans, so this card says its own states in words:
 * loading while it is out, and when it failed, that it did not load, with Retry. A failed read is never drawn
 * as an empty balance.
 */
import { SideCard } from '@/components/settings/parts/section-frame'
import { RETRY } from '@/components/shared/page/page-copy'
import { Button } from '@/components/ui/button'
import type { BillingSummary } from '@/hooks/use-billing-summary'
import { CREDITS_FAILED, CREDITS_LOADING, CREDITS_TITLE } from './copy'
import { CreditBalance } from './credit-balance'

/** What the card needs of the summary read; the react-query result is one. */
export interface SummaryRead {
  readonly data: BillingSummary | undefined
  readonly isError: boolean
  readonly isFetching: boolean
  refetch(): unknown
}

function SummaryFailed({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <div className="flex flex-col items-start gap-2" data-testid="billing-credits-failed">
      <p role="alert" className="m-0 text-[13px] leading-normal text-destructive">{CREDITS_FAILED}</p>
      <Button type="button" size="sm" variant="outline" onClick={onRetry}>{RETRY}</Button>
    </div>
  )
}

function CreditsBody({ summary, billingOpen }: { readonly summary: SummaryRead; readonly billingOpen: boolean }) {
  if (summary.data) return <CreditBalance summary={summary.data} billingOpen={billingOpen} />
  if (summary.isError && !summary.isFetching) return <SummaryFailed onRetry={() => { void summary.refetch() }} />
  return <p className="m-0 text-[13px] text-muted-foreground">{CREDITS_LOADING}</p>
}

export function CreditsCard({ summary, billingOpen }: { readonly summary: SummaryRead; readonly billingOpen: boolean }) {
  return (
    <SideCard title={CREDITS_TITLE} testId="billing-credits">
      <CreditsBody summary={summary} billingOpen={billingOpen} />
    </SideCard>
  )
}
