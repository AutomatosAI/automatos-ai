'use client'

/** LLM & Costs: the spend by who bills for the calls, and by what asked for them. */
import { useMemo } from 'react'

import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { formatCount, formatMoney, formatPercent } from '@/lib/analytics-figures'
import { laneLabel } from '@/lib/analytics-usage'
import { CostCard, NothingHere } from './cost-card'
import type { CostData } from './cost-data'
import { NO_CALLS, spendLine } from './spend-lines'
import { BillingBadge, CellNote, COST_ROWS_SHOWN, costText, FailedCalls, latencyText, SpendCell, SpendRow, SpendTable, type SpendColumn } from './spend-parts'

export interface CostBlockProps {
  readonly data: CostData
  readonly opening: CardOpening
  readonly onRetry: () => void
}

const PERCENT = 100

const PROVIDER_COLUMNS: readonly SpendColumn[] = [
  { label: 'Provider' },
  { label: 'Requests', right: true },
  { label: 'Tokens', right: true, from: 'md' },
  { label: 'Cost', right: true },
  { label: 'Latency', right: true, from: 'lg' },
]

interface ProviderRowProps {
  readonly provider: CostData['byProvider'][number]
  /** The period's total was read, so a share of it can be said. */
  readonly totalRead: boolean
}

function ProviderRow({ provider, totalRead }: ProviderRowProps) {
  return (
    <SpendRow>
      <SpendCell>
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span className="font-medium">{provider.label}</span>
          <BillingBadge billing={provider.billing} />
          <span className="text-[10px] text-muted-foreground">{provider.routes} route{provider.routes === 1 ? '' : 's'}</span>
        </div>
      </SpendCell>
      <SpendCell right>{formatCount(provider.requests)}<FailedCalls count={provider.errors} /></SpendCell>
      <SpendCell right from="md" className="text-muted-foreground">
        {formatCount(provider.tokens)}
        {provider.cacheReadTokens > 0 && <CellNote>{formatCount(provider.cacheReadTokens)} cached</CellNote>}
      </SpendCell>
      <SpendCell right className="font-medium">
        {costText(provider.cost, provider.tokens, provider.billing)}
        {totalRead && provider.cost > 0 && <CellNote>{formatPercent(provider.share * PERCENT)} of spend</CellNote>}
      </SpendCell>
      <SpendCell right from="lg" className="text-muted-foreground">{latencyText(provider.avgLatencyMs)}</SpendCell>
    </SpendRow>
  )
}

export function CostByProvider({ data, opening, onRetry }: CostBlockProps) {
  const rows = data.byProvider
  return (
    <CostCard
      id="providers" title="Cost by Provider" description="Who bills for the calls." summary={spendLine(rows, 'provider')}
      opening={opening} failed={data.failed.providers} what="The spend by provider" onRetry={onRetry}
    >
      {rows.length === 0 ? <NothingHere>{NO_CALLS}</NothingHere> : (
        <SpendTable label="Cost by provider" columns={PROVIDER_COLUMNS}>
          {rows.map((provider) => <ProviderRow key={provider.provider} provider={provider} totalRead={!data.failed.summary} />)}
        </SpendTable>
      )}
    </CostCard>
  )
}

const LANE_COLUMNS: readonly SpendColumn[] = [
  { label: 'Lane' },
  { label: 'Requests', right: true },
  { label: 'Tokens', right: true, from: 'md' },
  { label: 'Cost', right: true },
]

export function CostByLane({ data, opening, onRetry }: CostBlockProps) {
  const lanes = useMemo(() => [...data.byLane].sort((a, b) => (b.cost - a.cost) || (b.tokens - a.tokens)), [data.byLane])
  const rows = useFirstRows(lanes, COST_ROWS_SHOWN)
  return (
    <CostCard
      id="lanes" title="Spend by Lane" description="What asked for the calls: chats, tickets, Missions and the rest."
      summary={spendLine(lanes, 'lane')} opening={opening} failed={data.failed.lanes} what="The spend by lane" onRetry={onRetry}
    >
      {lanes.length === 0 ? <NothingHere>{NO_CALLS}</NothingHere> : (
        <>
          <SpendTable label="Spend by lane" columns={LANE_COLUMNS}>
            {rows.shown.map((lane) => (
              <SpendRow key={lane.lane}>
                <SpendCell>{laneLabel(lane.lane)}<FailedCalls count={lane.errors} /></SpendCell>
                <SpendCell right>{formatCount(lane.requests)}</SpendCell>
                <SpendCell right from="md" className="text-muted-foreground">{formatCount(lane.tokens)}</SpendCell>
                <SpendCell right className="font-medium">{formatMoney(lane.cost)}</SpendCell>
              </SpendRow>
            ))}
          </SpendTable>
          <ShowMore list={rows} />
        </>
      )}
    </CostCard>
  )
}
