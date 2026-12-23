'use client'

/**
 * LLM & Costs: the OpenRouter account. A balance has no history, so its figures are "now", whatever range the page
 * is on (PRD-315 6.6), and the card says so. The key itself lives in Settings.
 */
import { RefreshCw } from 'lucide-react'

import { FigureLine } from '@/components/shared/figure-line'
import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { Button } from '@/components/ui/button'
import { useSystemRole } from '@/contexts/role-context'
import { useOpenRouterCredits, useOpenRouterKeyInfo, useTriggerOpenRouterSync } from '@/hooks/use-unified-analytics'
import { formatMoney } from '@/lib/analytics-figures'
import { cn } from '@/lib/utils'
import { CostCard } from './costs/cost-card'
import { balanceLine } from './costs/spend-lines'
import { SomeFiguresFailed } from './read-failed'

type Credits = NonNullable<ReturnType<typeof useOpenRouterCredits>['data']>
type KeyInfo = NonNullable<ReturnType<typeof useOpenRouterKeyInfo>['data']>

const PERCENT = 100
const PERCENT_DECIMALS = 1
/** From these shares of the credits used up, the bar is a warning, and then an error. */
const NEARLY_SPENT = 90
const MOSTLY_SPENT = 70

function usedTone(percent: number): { readonly bar: string; readonly text: string } {
  if (percent >= NEARLY_SPENT) return { bar: 'bg-[hsl(var(--destructive))]', text: 'text-[hsl(var(--destructive))]' }
  if (percent >= MOSTLY_SPENT) return { bar: 'bg-[hsl(var(--warning))]', text: 'text-[hsl(var(--warning))]' }
  return { bar: 'bg-[hsl(var(--success))]', text: 'text-[hsl(var(--success))]' }
}

/** A key with no prepaid credits reports zeros: then only what the key used means anything. */
function Balance({ credits }: { readonly credits: Credits }) {
  const total = credits.total_credits ?? 0
  const used = credits.total_usage ?? 0
  if (total <= 0) return null
  const percent = Math.min(PERCENT, (used / total) * PERCENT)
  const tone = usedTone(percent)
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-1">
        <div>
          <p className="m-0 text-2xl font-bold tabular-nums">{formatMoney(total - used)}</p>
          <p className="m-0 text-xs text-muted-foreground">Remaining balance now</p>
        </div>
        <p className="m-0 text-sm text-muted-foreground">{formatMoney(used)} used of {formatMoney(total)}</p>
      </div>
      <div className="h-3 overflow-hidden rounded-full bg-secondary" aria-hidden="true">
        <div className={cn('h-full rounded-full transition-all duration-300', tone.bar)} style={{ width: `${percent}%` }} />
      </div>
      <p className={cn('m-0 text-xs', tone.text)}>{percent.toFixed(PERCENT_DECIMALS)}% of credits used</p>
    </div>
  )
}

/** What OpenRouter itself reports for this key. */
function KeyUsage({ info }: { readonly info: KeyInfo }) {
  const limit = info.limit_remaining
  return (
    <div className="space-y-2">
      <p className="m-0 text-xs text-muted-foreground">OpenRouter reports for this key (its own accounting)</p>
      <FigureLine
        label="Used on this OpenRouter key"
        figures={[
          { value: formatMoney(info.usage_daily), words: 'today' },
          { value: formatMoney(info.usage_weekly), words: 'this week' },
          { value: formatMoney(info.usage_monthly), words: 'this month' },
        ]}
      />
      {limit !== null && limit !== undefined && (
        <p className="m-0 text-xs text-muted-foreground">
          Rate limit remaining: {formatMoney(limit)}
          {info.is_free_tier && <span className="ml-2 text-[hsl(var(--warning))]">(Free tier)</span>}
        </p>
      )}
    </div>
  )
}

/** Reads the calls OpenRouter holds into this workspace's figures. */
function SyncActivity() {
  const sync = useTriggerOpenRouterSync()
  return (
    <div className="flex flex-wrap items-center gap-3">
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => sync.mutate()} disabled={sync.isLoading}>
        <RefreshCw className={cn('mr-2 h-4 w-4', sync.isLoading && 'animate-spin')} aria-hidden="true" />
        {sync.isLoading ? 'Syncing...' : 'Sync Activity'}
      </Button>
      {sync.isSuccess && (
        <p role="status" className="m-0 text-xs text-[hsl(var(--success))]">
          Synced {sync.data.synced} records{sync.data.skipped > 0 && ` (${sync.data.skipped} skipped)`}
        </p>
      )}
      {sync.isError && <p role="alert" className="m-0 text-xs text-[hsl(var(--destructive))]">Sync failed: {sync.error.message}</p>}
    </div>
  )
}

/** Nothing while the balance is read, and nothing where no OpenRouter key is set up. */
export function AnalyticsOpenRouterCredits({ opening }: { readonly opening: CardOpening }) {
  const { isSuperAdmin } = useSystemRole()
  const { data: credits, isLoading, refetch: readCredits } = useOpenRouterCredits()
  const { data: keyInfo, isError: keyInfoFailed, refetch: readKeyInfo } = useOpenRouterKeyInfo()
  if (isLoading || credits === null) return null
  return (
    <CostCard
      id="openrouter" title="OpenRouter Credits" description="As OpenRouter has it now. The time range above does not change these."
      summary={credits ? balanceLine(credits, keyInfo?.usage_monthly) : ''} opening={opening}
      failed={!credits} what="The OpenRouter balance" onRetry={() => { void readCredits() }}
    >
      <div className="space-y-4">
        <SomeFiguresFailed show={keyInfoFailed && !keyInfo} onRetry={() => { void readKeyInfo() }} />
        {credits && <Balance credits={credits} />}
        {keyInfo && <KeyUsage info={keyInfo} />}
        {isSuperAdmin && <SyncActivity />}
      </div>
    </CostCard>
  )
}
