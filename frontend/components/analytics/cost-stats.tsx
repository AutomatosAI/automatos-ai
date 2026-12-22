'use client'

import { Activity, AlertTriangle, DollarSign, Zap } from 'lucide-react'

import { StatsBar, type StatItem } from '@/components/shared/stats-bar'
import type { useCostAnalyticsUnified } from '@/hooks/use-unified-analytics'
import { DASH, formatCount, formatMoney, formatPercent, formatUnitPrice, unlessUnread } from '@/lib/analytics-figures'
import { shortenModelName } from '@/lib/analytics-usage'

type CostData = NonNullable<ReturnType<typeof useCostAnalyticsUnified>['data']>

const PERCENT = 100
const ONE_CENT = 0.01
const CENT_DECIMALS = 2

/** A fraction of a cent reads as cents: the four decimals of a dollar price were cut off in the tile. */
function perRequest(cost: number): string {
  return cost > 0 && cost < ONE_CENT ? `${(cost * PERCENT).toFixed(CENT_DECIMALS)}¢` : formatUnitPrice(cost)
}

/**
 * The amount leads, with the agent's name in the label, so a long name never cuts the number off. A session agent
 * has tokens and no dollars.
 */
function topSpenderStat(data: CostData): StatItem {
  const top = data.summary.mostExpensiveAgent
  const base = { icon: AlertTriangle, iconColor: 'text-primary' }
  if (!top) return { ...base, label: 'Top Spender', value: DASH, change: data.failed.byAgent ? DASH : 'No data' }
  return {
    ...base,
    label: `Top Spender · ${top.name}`,
    value: top.cost > 0 ? formatMoney(top.cost) : formatCount(top.tokens),
    change: top.model && top.model !== 'unknown'
      ? shortenModelName(top.model.split(' · ')[0])
      : `${formatCount(top.tokens)} tokens`,
  }
}

function costStats(data: CostData, days: number): StatItem[] {
  const { summary, failed } = data
  const providers = `${data.byProvider.length} provider${data.byProvider.length === 1 ? '' : 's'}`
  const cached = summary.cacheShare > 0 ? `${formatPercent(summary.cacheShare * PERCENT)} from cache` : 'API + sessions'
  return [
    { label: 'Total Cost', value: unlessUnread(failed.summary, formatMoney(summary.totalCost)),
      change: `${unlessUnread(failed.providers, providers)} · ${days}d`,
      icon: DollarSign, iconColor: 'text-[hsl(var(--success))]', globalIconKey: 'global_cost' },
    { label: 'Total Tokens', value: unlessUnread(failed.summary, formatCount(summary.totalTokens)),
      change: unlessUnread(failed.routes, cached), icon: Zap, iconColor: 'text-[hsl(var(--info))]' },
    { label: 'Cost per Request', value: unlessUnread(failed.summary, perRequest(summary.costPerTask)),
      change: `${unlessUnread(failed.summary, formatCount(summary.totalRequests))} requests`,
      icon: Activity, iconColor: 'text-[hsl(var(--agent))]' },
    topSpenderStat(data),
  ]
}

/** The LLM & Costs tab's four headline figures, for the period at the top of the page. */
export function CostStats({ data, days }: { readonly data: CostData; readonly days: number }) {
  return <StatsBar stats={costStats(data, days)} />
}
