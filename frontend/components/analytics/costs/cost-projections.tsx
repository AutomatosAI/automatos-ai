'use client'

/** LLM & Costs: what a month costs at the rate of the page's period, in all and by model. */
import { useMemo } from 'react'

import { FigureLine, type Figure } from '@/components/shared/figure-line'
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { Skeleton } from '@/components/ui/skeleton'
import { DASH, formatCount, formatMoney } from '@/lib/analytics-figures'
import { billingBadge, shortenModelName } from '@/lib/analytics-usage'
import { CostCard, NothingHere } from './cost-card'
import type { Projection, ProjectionRead } from './cost-data'
import { projectionLine, READING } from './spend-lines'
import { BillingBadge, colourAt, COST_ROWS_SHOWN, ShareBar } from './spend-parts'

type ProjectedModel = Projection['projected_by_model'][number]

/** So nothing is divided by a cost of zero. */
const SMALLEST_COST = 0.001
const CHANGE_DECIMALS = 1

function changeFigure(change: number | null | undefined): Figure {
  const words = 'on the period before'
  if (change === null || change === undefined) return { value: DASH, words }
  if (change === 0) return { value: '0%', words }
  return {
    value: `${change > 0 ? '+' : ''}${change.toFixed(CHANGE_DECIMALS)}%`, words,
    tone: change > 0 ? 'text-[hsl(var(--destructive))]' : 'text-[hsl(var(--success))]',
  }
}

function projectionFigures(projection: Projection): Figure[] {
  return [
    { value: formatMoney(projection.projected_monthly), words: 'a month at this rate' },
    { value: formatMoney(projection.daily_average), words: 'a day on average' },
    { value: formatMoney(projection.current_period_cost), words: 'in this period' },
    changeFigure(projection.change_percent),
  ]
}

function modelName(item: ProjectedModel): string {
  if (!item.label) return shortenModelName(item.key)
  return `${shortenModelName(item.model_id || item.key)} · ${item.provider_label || item.provider}`
}

/** Dollars a month; the tokens and who paid, where a plan or a free tier did. */
function monthly(item: ProjectedModel): string {
  if (item.projected_monthly_cost > 0) return `${formatMoney(item.projected_monthly_cost)}/mo`
  return `${formatCount(item.current_period_tokens || 0)} tokens · ${billingBadge(item.billing).label.toLowerCase()}`
}

function ByModel({ projection }: { readonly projection: Projection }) {
  const models = useMemo(
    () => [...(projection.projected_by_model ?? [])].sort((a, b) => b.projected_monthly_cost - a.projected_monthly_cost),
    [projection.projected_by_model],
  )
  const rows = useFirstRows(models, COST_ROWS_SHOWN)
  if (models.length === 0) return null
  const most = Math.max(SMALLEST_COST, models[0].projected_monthly_cost)
  return (
    <div>
      <h3 className="mb-3 mt-0 text-[13px] font-medium text-muted-foreground">A month at this rate, by model</h3>
      <ul aria-label="A month at this rate, by model" className="m-0 list-none space-y-2.5 p-0">
        {rows.shown.map((item, index) => (
          <li key={item.key}>
            {/* PRD-246: on a phone the value takes its own line under the name rather than squeezing beside it */}
            <div className="mb-1 flex flex-wrap items-center justify-between gap-x-4 gap-y-0.5">
              <span className="flex flex-wrap items-center gap-2 text-xs text-foreground">{modelName(item)}<BillingBadge billing={item.billing} /></span>
              <span className="font-mono text-xs font-medium">{monthly(item)}</span>
            </div>
            <ShareBar share={item.projected_monthly_cost / most} colour={colourAt(index)} className="h-2 w-full" />
          </li>
        ))}
      </ul>
      <ShowMore list={rows} />
    </div>
  )
}

function ProjectionBody({ read }: { readonly read: ProjectionRead }) {
  if (read.isLoading) return <Skeleton className="h-24 w-full rounded-xl" />
  if (!read.data) return <NothingHere>No projection for this period</NothingHere>
  return (
    <div className="space-y-5">
      <FigureLine label="Cost projections" figures={projectionFigures(read.data)} />
      <ByModel projection={read.data} />
    </div>
  )
}

function summaryOf(read: ProjectionRead): string {
  if (read.isLoading) return READING
  return read.data ? projectionLine(read.data) : 'No projection for this period'
}

interface CostProjectionsProps {
  readonly read: ProjectionRead
  readonly opening: CardOpening
}

export function CostProjections({ read, opening }: CostProjectionsProps) {
  return (
    <CostCard
      id="projections" title="Cost Projections" description="What a month costs at the rate of this period."
      summary={summaryOf(read)} opening={opening} failed={read.isError && !read.data}
      what="The cost projections" onRetry={() => { void read.refetch() }}
    >
      <ProjectionBody read={read} />
    </CostCard>
  )
}
