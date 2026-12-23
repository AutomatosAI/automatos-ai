'use client'

/** LLM & Costs: every model called in the period, on the provider that served it. */
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import { Badge } from '@/components/ui/badge'
import { DASH, formatCount, formatPercent, formatUnitPrice } from '@/lib/analytics-figures'
import { shortenModelName } from '@/lib/analytics-usage'
import type { CostBlockProps } from './cost-by-source'
import { CostCard, NothingHere } from './cost-card'
import type { CostData } from './cost-data'
import { modelsLine } from './spend-lines'
import { BillingBadge, CellNote, colourAt, COST_ROWS_SHOWN, costText, FailedCalls, ShareBar, SpendCell, SpendRow, SpendTable, type SpendColumn } from './spend-parts'

const PERCENT = 100
/** So nothing is divided by a cost of zero. */
const SMALLEST_COST = 0.001

const COLUMNS: readonly SpendColumn[] = [
  { label: 'Model' },
  { label: 'Provider' },
  { label: 'Requests', right: true },
  { label: 'Input', right: true, from: 'md' },
  { label: 'Output', right: true, from: 'md' },
  { label: 'Cost', right: true },
  { label: 'Share', from: 'lg' },
  { label: 'Avg/Req', right: true, from: 'lg' },
]

interface ModelRowProps {
  readonly model: CostData['byModel'][number]
  readonly colour: string
  /** The costliest model's cost: the longest bar. */
  readonly most: number
  /** What the period cost in all; null when that could not be read. */
  readonly total: number | null
}

/** "42%" of the period's cost; a dash when the total it is a share of could not be read. */
function shareText(cost: number, total: number | null): string {
  if (total === null) return DASH
  return formatPercent(total > 0 ? (cost / total) * PERCENT : 0)
}

function ModelRow({ model, colour, most, total }: ModelRowProps) {
  const tokens = model.inputTokens + model.outputTokens
  return (
    <SpendRow>
      <SpendCell>
        <div className="flex items-center gap-2.5">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: colour }} />
          <Badge variant="secondary" className="font-mono text-xs">{shortenModelName(model.model)}</Badge>
          <FailedCalls count={model.errors} />
        </div>
      </SpendCell>
      <SpendCell>
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1"><span>{model.providerLabel}</span><BillingBadge billing={model.billing} /></div>
      </SpendCell>
      <SpendCell right>{formatCount(model.requests)}</SpendCell>
      <SpendCell right from="md" className="text-muted-foreground">
        {formatCount(model.inputTokens)}
        {model.cacheReadTokens > 0 && <CellNote>{formatCount(model.cacheReadTokens)} cached</CellNote>}
      </SpendCell>
      <SpendCell right from="md" className="text-muted-foreground">{formatCount(model.outputTokens)}</SpendCell>
      <SpendCell right className="font-medium">{costText(model.totalCost, tokens, model.billing)}</SpendCell>
      <SpendCell from="lg" className="w-48">
        <div className="flex items-center gap-2">
          <ShareBar share={model.totalCost / most} colour={colour} className="h-1.5 flex-1" />
          <span className="w-8 text-right text-[10px] text-muted-foreground">{shareText(model.totalCost, total)}</span>
        </div>
      </SpendCell>
      <SpendCell right from="lg" className="font-mono text-muted-foreground">{formatUnitPrice(model.avgCostPerRequest)}</SpendCell>
    </SpendRow>
  )
}

export function CostByModel({ data, opening, onRetry }: CostBlockProps) {
  const models = data.byModel
  const rows = useFirstRows(models, COST_ROWS_SHOWN)
  const most = Math.max(SMALLEST_COST, ...models.map((model) => model.totalCost))
  const total = data.failed.summary ? null : data.summary.totalCost
  return (
    <CostCard
      id="models" title="Token Usage by Model" description="Every model called in the period: its tokens, its cost and its share of the spend."
      summary={modelsLine(models)} opening={opening} failed={data.failed.routes} what="Token usage" onRetry={onRetry}
    >
      {models.length === 0 ? <NothingHere>No token usage in this period</NothingHere> : (
        <>
          <SpendTable label="Token usage by model" columns={COLUMNS}>
            {rows.shown.map((model, index) => (
              <ModelRow key={model.key} model={model} colour={colourAt(index)} most={most} total={total} />
            ))}
          </SpendTable>
          <ShowMore list={rows} />
        </>
      )}
    </CostCard>
  )
}
