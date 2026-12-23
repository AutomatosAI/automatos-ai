'use client'

/**
 * What the work cost (PRD-307 Wave 3): the cost of one finished ticket, Mission and Playbook run, what went on work that
 * failed, where the spend went by outcome, and each Playbook's cost. The outcomes add up to the page's total cost.
 * A read that failed says so, with a button to try again: it never shows $0. It folds to its total, as the other blocks
 * of the page do (PRD-315 6.6).
 */
import { CostCard } from '@/components/analytics/costs/cost-card'
import { READING, workLine } from '@/components/analytics/costs/spend-lines'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { Skeleton } from '@/components/ui/skeleton'
import { useWorkCost, type WorkCostData } from '@/hooks/use-work-cost'
import { formatCount, formatMoney } from '@/lib/analytics-figures'
import {
  OUTCOME_LABELS, eachText, failedNote, finishedNote, outcomeCostText, playbookCostText, playbookFailedText, usedAPlan,
  usedNothing,
} from '@/lib/work-cost'
import { CostTable, type CostColumn } from './cost-table'

const TITLE = 'What the work cost'
const WHAT_IT_SHOWS = 'What one finished ticket, Mission and Playbook run cost, and what went on work that failed.'
const HOW_IT_IS_WORKED_OUT = 'Each average includes the work that failed or was cancelled.'
const PLAN_NOTE = 'Work on a subscription has no dollar figure, so it is counted but not in the averages.'

const OUTCOME_COLUMNS: readonly CostColumn[] = [
  { label: 'Outcome' },
  { label: 'How many', figure: true },
  { label: 'Tokens', figure: true, wideOnly: true },
  { label: 'Cost', figure: true },
]
const PLAYBOOK_COLUMNS: readonly CostColumn[] = [
  { label: 'Playbook' },
  { label: 'Runs', figure: true },
  { label: 'Successful', figure: true, wideOnly: true },
  { label: 'Cost', figure: true },
  { label: 'Each successful run', figure: true },
  { label: 'Spent on failed runs', figure: true, wideOnly: true },
]

function Figure({ label, value, note }: { readonly label: string; readonly value: string; readonly note: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-sm text-muted-foreground">{label}</dt>
      <dd className="m-0 mt-1 text-2xl font-semibold tabular-nums text-foreground">{value}</dd>
      <dd className="m-0 mt-1 text-xs text-muted-foreground">{note}</dd>
    </div>
  )
}

function Figures({ cost }: { readonly cost: WorkCostData }) {
  const each = [
    { label: 'One finished ticket', work: cost.tasks },
    { label: 'One finished Mission', work: cost.missions },
    { label: 'One successful Playbook run', work: cost.playbook_runs },
  ]
  return (
    <dl className="m-0 grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
      {each.map(({ label, work }) => (
        <Figure key={label} label={label} value={eachText(work.cost_per_finished_usd)} note={finishedNote(work)} />
      ))}
      <Figure label="Spent on failed work" value={formatMoney(cost.failed_cost_usd)} note={failedNote(cost)} />
    </dl>
  )
}

function Outcomes({ cost }: { readonly cost: WorkCostData }) {
  const rows = cost.outcomes.map((line) => ({
    id: line.outcome,
    cells: [OUTCOME_LABELS[line.outcome], line.pieces ?? '', formatCount(line.tokens), outcomeCostText(line)],
  }))
  return <CostTable caption="Where the spend went" columns={OUTCOME_COLUMNS} rows={rows} />
}

function Playbooks({ cost }: { readonly cost: WorkCostData }) {
  if (cost.playbooks.length === 0) return null
  const more = cost.playbooks_total - cost.playbooks.length
  const rows = cost.playbooks.map((line) => ({
    id: line.recipe_id,
    cells: [line.name, line.runs, line.success_runs, playbookCostText(line), eachText(line.cost_per_success_usd),
      playbookFailedText(line)],
  }))
  return (
    <div>
      <CostTable caption="Playbooks, the costliest first" columns={PLAYBOOK_COLUMNS} rows={rows} />
      {more > 0 && <p className="m-0 px-4 pt-3 text-xs text-muted-foreground">And {more} more that cost less.</p>}
    </div>
  )
}

function WorkCostBody({ cost }: { readonly cost: WorkCostData }) {
  if (usedNothing(cost)) {
    return <p className="m-0 py-6 text-center text-sm text-muted-foreground">No work used a model in this period.</p>
  }
  return (
    <div className="space-y-8">
      <div className="space-y-4">
        <Figures cost={cost} />
        <p className="m-0 text-xs text-muted-foreground">
          {HOW_IT_IS_WORKED_OUT}{usedAPlan(cost) && ` ${PLAN_NOTE}`}
        </p>
      </div>
      <Outcomes cost={cost} />
      <Playbooks cost={cost} />
    </div>
  )
}

interface WorkCostProps {
  readonly days: number
  readonly opening: CardOpening
}

export function WorkCost({ days, opening }: WorkCostProps) {
  const { data, isError, refetch } = useWorkCost(days)
  return (
    <CostCard
      id="work" title={TITLE} description={WHAT_IT_SHOWS} summary={data ? workLine(data) : READING} opening={opening}
      failed={isError && !data} what={TITLE} onRetry={() => { void refetch() }}
    >
      {data ? <WorkCostBody cost={data} /> : <Skeleton className="h-64 w-full rounded-xl" />}
    </CostCard>
  )
}
