'use client'

/**
 * PRD-293 US-409 — the order patterns sync, in the side column: which orders to analyse (the last 90 days, 180
 * days, a year, or all of them), the last run's facts and Sync orders. A wider window asks for more orders in
 * common before two products count as bought together. Read-only, the facts without the choice or the button.
 */
import { useState } from 'react'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { startShopifyOrdersSync, getShopifyOrdersSyncStatus } from '@/lib/sites/api'
import { cn } from '@/lib/utils'
import {
  LAST_DURATION, ORDER_WINDOWS, ORDERS_COUNT, ORDERS_EDGES, ORDERS_LINE, ORDERS_LOADING, ORDERS_NEVER, ORDERS_NOTE, ORDERS_SYNC,
  ORDERS_SYNCING, ORDERS_TITLE, ORDERS_WINDOW, ORDERS_WINDOW_FACT, windowDaysWords,
} from './copy'
import type { SyncCardOwnProps } from './catalog-sync-card'
import { StartButton, SyncCard, SyncFacts, SyncLines, SyncNote, countWords, durationWords } from './sync-parts'
import { useSyncRun } from './use-sync-run'

/** Orders take longer than the catalog; a run still going after ten minutes did not finish. */
const STUCK_AFTER_SECONDS = 600
const DEFAULT_WINDOW_DAYS = 90
const ALL_TIME = 0
const WIDE_WINDOW_DAYS = 365
const WIDE_MIN_SUPPORT = 3
const NARROW_MIN_SUPPORT = 2

function minSupportFor(days: number): number {
  return days === ALL_TIME || days >= WIDE_WINDOW_DAYS ? WIDE_MIN_SUPPORT : NARROW_MIN_SUPPORT
}

function WindowChoice({ days, disabled, onChoose }: { readonly days: number; readonly disabled: boolean; readonly onChoose: (days: number) => void }) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-[11.5px] text-muted-foreground">{ORDERS_WINDOW}</span>
      <div className="inline-flex w-fit overflow-hidden rounded-md border border-border" role="group" aria-label={ORDERS_WINDOW}>
        {ORDER_WINDOWS.map((option, index) => (
          <button key={option.days} type="button" title={option.hint} aria-pressed={days === option.days} disabled={disabled}
            onClick={() => onChoose(option.days)}
            className={cn('px-2.5 py-1.5 text-xs', index > 0 && 'border-l border-border', FOCUS_RING,
              days === option.days ? 'bg-secondary text-foreground' : 'text-muted-foreground hover:text-foreground')}>
            {option.label}
          </button>
        ))}
      </div>
    </div>
  )
}

export function OrdersSyncCard({ workspaceId, readOnly }: SyncCardOwnProps) {
  const run = useSyncRun('orders', workspaceId, getShopifyOrdersSyncStatus, STUCK_AFTER_SECONDS)
  const [days, setDays] = useState(DEFAULT_WINDOW_DAYS)
  const status = run.status
  const start = () => run.start((workspace) => startShopifyOrdersSync(workspace, { days, minSupport: minSupportFor(days) }))
  return (
    <SyncCard title={ORDERS_TITLE} testId="orders-sync" run={run}>
      <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{ORDERS_LINE}</p>
      {!readOnly && <WindowChoice days={days} disabled={run.starting} onChoose={setDays} />}
      {status?.status === 'complete' && (
        <SyncFacts facts={[
          [ORDERS_EDGES, countWords(status.fbt_edges_added)],
          [ORDERS_COUNT, countWords(status.total_orders_analysed)],
          [ORDERS_WINDOW_FACT, windowDaysWords(status.days_window ?? status.days ?? DEFAULT_WINDOW_DAYS)],
          [LAST_DURATION, durationWords(status.duration_seconds)],
        ]} />
      )}
      <SyncLines run={run} loadingWords={ORDERS_LOADING} neverWords={ORDERS_NEVER} />
      {!readOnly && <StartButton run={run} label={ORDERS_SYNC} busyLabel={ORDERS_SYNCING} onStart={() => { void start() }} />}
      <SyncNote>{ORDERS_NOTE}</SyncNote>
    </SyncCard>
  )
}
