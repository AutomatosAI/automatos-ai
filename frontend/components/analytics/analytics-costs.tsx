'use client'

/**
 * LLM & Costs. The range at the top of the page is the range of every block here (PRD-315 6.6): none keeps one of its
 * own. The total and the cost of each day stay open; the rest are cards that fold, each saying its total in a line
 * while closed. A block whose figures could not be read starts open, with Retry.
 */
import { useCallback } from 'react'
import { Activity, AlertTriangle, DollarSign, Zap } from 'lucide-react'

import { OpenCloseAll } from '@/components/shared/fold/settings-card'
import { useCardState, type CardsStart } from '@/components/shared/fold/use-card-state'
import { StatsBar } from '@/components/shared/stats-bar'
import { Skeleton } from '@/components/ui/skeleton'
import { useCostAnalyticsUnified, useCostProjections, useDailyCostByModel, useOpenRouterCredits } from '@/hooks/use-unified-analytics'
import { periodFor } from '@/hooks/unified-analytics/shared'
import { useWorkCost } from '@/hooks/use-work-cost'
import { AnalyticsOpenRouterCredits } from './analytics-openrouter-credits'
import { CostStats } from './cost-stats'
import { CostByAgent } from './costs/cost-by-agent'
import { CostByModel } from './costs/cost-by-model'
import { CostByLane, CostByProvider } from './costs/cost-by-source'
import { COST_CARDS } from './costs/cost-card'
import type { CostData, DailyCostRead, ProjectionRead } from './costs/cost-data'
import { CostProjections } from './costs/cost-projections'
import { CostTrend } from './costs/cost-trend'
import { ModelComparison } from './costs/model-comparison'
import { useComparedRoutes, type ComparedRoutes } from './model-comparison-picker'
import { FiguresFailed, SomeFiguresFailed } from './read-failed'
import { WorkCost } from './work-cost/work-cost'

/** The name the open cards are kept under in this browser. */
const COST_CARDS_KEPT_AS = 'analytics.costs'
const WAITING = '...'

const WAITING_STATS = [
  { label: 'Total Cost', value: WAITING, icon: DollarSign, iconColor: 'text-[hsl(var(--success))]' },
  { label: 'Total Tokens', value: WAITING, icon: Zap, iconColor: 'text-[hsl(var(--info))]' },
  { label: 'Cost per Request', value: WAITING, icon: Activity, iconColor: 'text-[hsl(var(--agent))]' },
  { label: 'Top Spender', value: WAITING, icon: AlertTriangle, iconColor: 'text-primary' },
]

/** Which cards could not be read, by their id. */
function useUnread({ failed }: CostData, projected: ProjectionRead, days: number): Readonly<Record<string, boolean>> {
  const credits = useOpenRouterCredits()
  const work = useWorkCost(days)
  return {
    work: work.isError && !work.data,
    providers: failed.providers, lanes: failed.lanes, models: failed.routes, agents: failed.byAgent,
    projections: projected.isError && !projected.data, openrouter: credits.isError && !credits.data,
  }
}

/** The cards that fold: closed, but for one that could not be read. */
function useCostCards(data: CostData, projected: ProjectionRead, days: number) {
  const unread = useUnread(data, projected, days)
  const names = COST_CARDS.filter((id) => unread[id]).join(' ')
  const start = useCallback((id: string): CardsStart => (names.split(' ').includes(id) ? 'open' : 'closed'), [names])
  return useCardState(COST_CARDS, start, COST_CARDS_KEPT_AS)
}

interface CostBlocksProps {
  readonly data: CostData
  readonly daily: DailyCostRead
  readonly projected: ProjectionRead
  readonly compared: ComparedRoutes
  readonly days: number
  readonly onRetry: () => void
}

function CostBlocks({ data, daily, projected, compared, days, onRetry }: CostBlocksProps) {
  const cards = useCostCards(data, projected, days)
  return (
    <div className="space-y-6">
      <SomeFiguresFailed show={data.someFailed} onRetry={onRetry} />
      <CostStats data={data} days={days} />
      <CostTrend data={data} daily={daily} days={days} />
      <div className="space-y-3">
        <OpenCloseAll cards={cards} />
        <WorkCost days={days} opening={cards.bind('work')} />
        <CostByProvider data={data} opening={cards.bind('providers')} onRetry={onRetry} />
        <CostByLane data={data} opening={cards.bind('lanes')} onRetry={onRetry} />
        <CostByModel data={data} opening={cards.bind('models')} onRetry={onRetry} />
        <CostByAgent data={data} opening={cards.bind('agents')} onRetry={onRetry} />
        <CostProjections read={projected} opening={cards.bind('projections')} />
        <ModelComparison compared={compared} period={periodFor(days)} opening={cards.bind('comparison')} />
        <AnalyticsOpenRouterCredits opening={cards.bind('openrouter')} />
      </div>
    </div>
  )
}

function CostsLoading() {
  return (
    <div className="space-y-6">
      <StatsBar stats={WAITING_STATS} loading />
      <Skeleton className="h-80 w-full rounded-2xl" />
    </div>
  )
}

export function AnalyticsCosts({ days }: { readonly days: number }) {
  const period = periodFor(days)
  const { data, isLoading, refetch } = useCostAnalyticsUnified(days)
  const daily = useDailyCostByModel(period)
  const projected = useCostProjections(period)
  // Kept here, over the skeleton: a new range must not clear the models being compared.
  const compared = useComparedRoutes()
  const retry = () => { void refetch() }

  if (isLoading) return <CostsLoading />
  if (!data) return <FiguresFailed what="Spend figures" onRetry={retry} />
  return <CostBlocks data={data} daily={daily} projected={projected} compared={compared} days={days} onRetry={retry} />
}
