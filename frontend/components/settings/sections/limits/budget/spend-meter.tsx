'use client'

/**
 * PRD-307 §10.1 — what this workspace spent in the day or the month, against its limit: the figures, a bar, the
 * state in words (close to the limit, reached) and when it resets. With no limit there is no bar: only the spend.
 */
import { cn } from '@/lib/utils'
import { usedOfLimit, usedWithoutLimit } from '../copy'
import type { BudgetPeriod } from './budget-api'
import { METER_NAMES, NEAR_LINE, REACHED_STOPS, REACHED_WARNS, SPENT_LABELS, resetsLine } from './copy'
import type { PeriodName } from './copy'

const FULL = 100
const NEAR = 80

export type MeterState = 'under' | 'near' | 'reached'

/** Where the spend stands against the limit, from the figures themselves. */
export function meterState(spent: number, limit: number): MeterState {
  if (spent >= limit) return 'reached'
  return (spent / limit) * FULL >= NEAR ? 'near' : 'under'
}

const BAR_TONES: Readonly<Record<MeterState, string>> = { under: 'bg-primary', near: 'bg-warning', reached: 'bg-destructive' }

function stateLine(state: MeterState, hardStop: boolean): string | null {
  if (state === 'under') return null
  if (state === 'near') return NEAR_LINE
  return hardStop ? REACHED_STOPS : REACHED_WARNS
}

export interface SpendMeterProps {
  readonly name: PeriodName
  readonly period: BudgetPeriod
  /** The saved limit; null when there is none. */
  readonly limit: number | null
  readonly hardStop: boolean
}

function LimitMeter({ name, period, limit, hardStop }: SpendMeterProps & { readonly limit: number }) {
  const spent = period.spent_usd
  const state = meterState(spent, limit)
  /** Rounded down: 99.6% is not yet 100%. */
  const percent = Math.floor((spent / limit) * FULL)
  const line = stateLine(state, hardStop)
  return (
    <>
      <div className="flex justify-between gap-3 text-[13px]">
        <span className="font-medium">{SPENT_LABELS[name]}</span>
        <span className="font-mono" data-testid={`budget-figures-${name}`}>{usedOfLimit(spent, limit, percent)}</span>
      </div>
      <div
        role="progressbar" aria-label={METER_NAMES[name]} aria-valuemin={0} aria-valuemax={limit}
        aria-valuenow={Math.min(spent, limit)} aria-valuetext={usedOfLimit(spent, limit, percent)}
        className="h-2 overflow-hidden rounded-full bg-muted"
      >
        <div className={cn('h-full', BAR_TONES[state])} style={{ width: `${Math.min(percent, FULL)}%` }} />
      </div>
      <p className="m-0 text-[12.5px] leading-normal text-muted-foreground" data-testid={`budget-state-${name}`} data-state={state}>
        {line && <strong className="font-medium text-foreground">{line} </strong>}
        {resetsLine(period.resets_at)}
      </p>
    </>
  )
}

export function SpendMeter(props: SpendMeterProps) {
  const { name, period, limit } = props
  return (
    <div data-testid={`budget-meter-${name}`} className="flex flex-col gap-2 rounded-lg border border-border bg-secondary/40 px-4 py-3.5">
      {limit === null ? (
        <div className="flex justify-between gap-3 text-[13px]">
          <span className="font-medium">{SPENT_LABELS[name]}</span>
          <span className="font-mono" data-testid={`budget-figures-${name}`}>{usedWithoutLimit(period.spent_usd)}</span>
        </div>
      ) : <LimitMeter {...props} limit={limit} />}
    </div>
  )
}
