'use client'

/**
 * PRD-293 US-410, D27 — today's spend against the limit in force, under the daily spend limit row, as the Limits
 * frame draws it: "Used today", the figures, a bar, and what happens at the limit. With no limit there is no bar:
 * today's spend is said in words and so is the absence of a limit.
 */
import {
  SPEND_BAR_NAME, SPEND_READING, SPEND_UNREADABLE, USED_TODAY, WHEN_REACHED, WHEN_REACHED_LEAD, usedOfLimit,
  usedWithoutLimit,
} from './copy'
import type { DailySpend, SpendRead } from './use-daily-spend'

const PERCENT = 100

/** Whole percent of the limit spent; the bar stops at full, the words keep the real figure. */
function percentOf(spend: DailySpend, limit: number): number {
  return Math.round((spend.spent_today_usd / limit) * PERCENT)
}

function LimitBar({ spend, limit }: { readonly spend: DailySpend; readonly limit: number }) {
  const percent = percentOf(spend, limit)
  return (
    <>
      <div className="flex justify-between text-[13px]">
        <span className="font-medium">{USED_TODAY}</span>
        <span className="font-mono" data-testid="spend-figures">{usedOfLimit(spend.spent_today_usd, limit, percent)}</span>
      </div>
      <div
        role="progressbar" aria-label={SPEND_BAR_NAME} aria-valuemin={0} aria-valuemax={limit}
        aria-valuenow={spend.spent_today_usd} className="h-2 overflow-hidden rounded-full bg-muted"
      >
        <div className="h-full bg-primary" style={{ width: `${Math.min(percent, PERCENT)}%` }} />
      </div>
      <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">
        <strong className="font-medium text-foreground">{WHEN_REACHED_LEAD}</strong> {WHEN_REACHED}
      </p>
    </>
  )
}

function SpendBody({ read }: { readonly read: SpendRead }) {
  if (read.state === 'loading') return <p className="m-0 text-[12.5px] text-muted-foreground">{SPEND_READING}</p>
  if (read.state === 'failed') return <p role="alert" className="m-0 text-[12.5px] text-muted-foreground">{SPEND_UNREADABLE}</p>
  const { spend } = read
  if (spend.limit_usd === null || spend.limit_usd <= 0) {
    return (
      <div className="flex justify-between gap-3 text-[13px]">
        <span className="font-medium">{USED_TODAY}</span>
        <span className="font-mono" data-testid="spend-figures">{usedWithoutLimit(spend.spent_today_usd)}</span>
      </div>
    )
  }
  return <LimitBar spend={spend} limit={spend.limit_usd} />
}

export function SpendBar({ read }: { readonly read: SpendRead }) {
  return (
    <div data-testid="spend-bar" className="flex flex-col gap-2 rounded-lg border border-border bg-secondary/40 px-4 py-3.5">
      <SpendBody read={read} />
    </div>
  )
}
