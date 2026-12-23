'use client'

/** LLM & Costs: what each agent used in the period, on the model it ran on most. */
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import { Badge } from '@/components/ui/badge'
import { formatCount } from '@/lib/analytics-figures'
import type { AgentUsageRow } from '@/lib/analytics-usage'
import type { CostBlockProps } from './cost-by-source'
import { CostCard, NothingHere } from './cost-card'
import { NO_CALLS, spendLine } from './spend-lines'
import { BillingBadge, CellNote, colourOf, COST_ROWS_SHOWN, costText, FailedCalls, ShareBar, SpendCell, SpendRow, SpendTable, type SpendColumn } from './spend-parts'

const SMALLEST_COST = 0.001
/** An agent that used anything has a bar that can be seen. */
const SMALLEST_BAR = 0.02

const COLUMNS: readonly SpendColumn[] = [
  { label: 'Agent' },
  { label: 'Runs on' },
  { label: 'Tokens', right: true },
  { label: 'Cost', right: true },
  { label: 'Requests', right: true, from: 'md' },
]

/** Its cost against the costliest agent's; its tokens against the most, where a plan or a free tier paid. */
function shareOf(agent: AgentUsageRow, agents: readonly AgentUsageRow[]): number {
  const share = agent.cost > 0
    ? agent.cost / Math.max(SMALLEST_COST, ...agents.map((row) => row.cost))
    : agent.tokens / Math.max(1, ...agents.map((row) => row.tokens))
  return Math.max(SMALLEST_BAR, share)
}

function AgentRow({ agent, share }: { readonly agent: AgentUsageRow; readonly share: number }) {
  return (
    <SpendRow>
      <SpendCell className="font-medium">
        {agent.name}
        {agent.status === 'deleted' && <span className="ml-2 text-[10px] text-muted-foreground">deleted</span>}
      </SpendCell>
      <SpendCell>
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <Badge variant="secondary" className="font-mono text-xs">{agent.modelLabel}</Badge>
          <BillingBadge billing={agent.billing} />
        </div>
      </SpendCell>
      <SpendCell right>
        {formatCount(agent.tokens)}
        {agent.cacheReadTokens > 0 && <CellNote>{formatCount(agent.cacheReadTokens)} cached</CellNote>}
      </SpendCell>
      <SpendCell right>
        <div className="flex flex-col items-end gap-1.5">
          <span className="font-medium">{costText(agent.cost, agent.tokens, agent.billing)}</span>
          <ShareBar share={share} colour={colourOf(agent.modelLabel)} className="h-1 w-24" />
        </div>
      </SpendCell>
      <SpendCell right from="md" className="text-muted-foreground">{formatCount(agent.requests)}<FailedCalls count={agent.errors} /></SpendCell>
    </SpendRow>
  )
}

export function CostByAgent({ data, opening, onRetry }: CostBlockProps) {
  const agents = data.byAgent
  const rows = useFirstRows(agents, COST_ROWS_SHOWN)
  return (
    <CostCard
      id="agents" title="Cost by Agent" description="What each agent used, and the model it ran on most."
      summary={spendLine(agents, 'agent')} opening={opening} failed={data.failed.byAgent} what="The spend by agent" onRetry={onRetry}
    >
      {agents.length === 0 ? <NothingHere>{NO_CALLS}</NothingHere> : (
        <>
          <SpendTable label="Cost by agent" columns={COLUMNS}>
            {rows.shown.map((agent) => <AgentRow key={agent.id} agent={agent} share={shareOf(agent, agents)} />)}
          </SpendTable>
          <ShowMore list={rows} />
        </>
      )}
    </CostCard>
  )
}
