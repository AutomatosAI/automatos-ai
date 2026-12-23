'use client'

/**
 * LLM & Costs: up to four models side by side, over the page's period. The card shows the ones chosen and their
 * figures; the catalogue they come from opens in a dialog (../model-comparison-picker.tsx).
 */
import type { ReactNode } from 'react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'
import type { ModelRoute } from '@/components/models/model-types'
import { useModelComparison } from '@/hooks/use-unified-analytics'
import { DASH, formatCount, formatMoney, formatUnitPrice } from '@/lib/analytics-figures'
import { billingBadge, shortenModelName } from '@/lib/analytics-usage'
import { comparisonKey, ModelComparisonPicker, type ComparedRoutes } from '../model-comparison-picker'
import { FiguresFailed } from '../read-failed'
import { NothingHere } from './cost-card'
import { comparisonLine, NOT_READ, PICK_MODELS } from './spend-lines'
import { latencyText, SpendCell, SpendRow, SpendTable, type SpendColumn } from './spend-parts'

type ComparisonRead = ReturnType<typeof useModelComparison>
type ComparedModel = NonNullable<ComparisonRead['data']>[number]

const PERCENT = 100
const RATE_DECIMALS = 1
/** From these shares of failed calls up, the figure is a warning, and then an error. */
const ERRORS_TO_WATCH = 1
const ERRORS_TOO_MANY = 5

/** The server's rates are shares from 0 to 1. A model with no calls in the period has none. */
function percentOf(rate: number, model: ComparedModel): string {
  return model.total_requests === 0 ? DASH : `${(rate * PERCENT).toFixed(RATE_DECIMALS)}%`
}

function errorTone(model: ComparedModel): string | undefined {
  const percent = model.error_rate * PERCENT
  if (model.total_requests === 0) return undefined
  if (percent > ERRORS_TOO_MANY) return 'text-[hsl(var(--destructive))]'
  return percent > ERRORS_TO_WATCH ? 'text-[hsl(var(--warning))]' : 'text-[hsl(var(--success))]'
}

interface Measure {
  readonly label: string
  readonly value: (model: ComparedModel) => ReactNode
}

const MEASURES: readonly Measure[] = [
  { label: 'Provider', value: (model) => (model.provider_label ? `${model.provider_label} · ${billingBadge(model.billing).label}` : model.provider || DASH) },
  { label: 'Input Cost/1K', value: (model) => formatUnitPrice(model.input_cost_per_1k) },
  { label: 'Output Cost/1K', value: (model) => formatUnitPrice(model.output_cost_per_1k) },
  { label: 'Total Requests', value: (model) => formatCount(model.total_requests) },
  { label: 'Total Tokens', value: (model) => formatCount(model.total_tokens) },
  { label: 'Total Cost', value: (model) => <span className="font-medium">{formatMoney(model.total_cost)}</span> },
  { label: 'Avg Latency', value: (model) => latencyText(model.avg_latency_ms) },
  { label: 'Error Rate', value: (model) => <span className={errorTone(model)}>{percentOf(model.error_rate, model)}</span> },
  { label: 'Success Rate', value: (model) => percentOf(model.success_rate, model) },
]

const modelKey = (model: ComparedModel) => `${model.model_id}@${model.provider}`

function columnsOf(models: readonly ComparedModel[]): SpendColumn[] {
  const names = models.map((model) => ({ id: modelKey(model), label: model.display_name || shortenModelName(model.model_id), right: true }))
  return [{ label: 'Metric' }, ...names]
}

function ComparisonTable({ models }: { readonly models: readonly ComparedModel[] }) {
  return (
    <SpendTable label="Model comparison" columns={columnsOf(models)}>
      {MEASURES.map(({ label, value }) => (
        <SpendRow key={label}>
          <SpendCell className="text-xs text-muted-foreground">{label}</SpendCell>
          {models.map((model) => <SpendCell key={modelKey(model)} right>{value(model)}</SpendCell>)}
        </SpendRow>
      ))}
    </SpendTable>
  )
}

function ComparisonBody({ read, none }: { readonly read: ComparisonRead; readonly none: boolean }) {
  if (none) return <NothingHere>{PICK_MODELS}</NothingHere>
  if (read.isLoading) return <Skeleton className="h-64 w-full rounded-xl" />
  if (read.isError && !read.data) return <FiguresFailed what="The comparison" onRetry={() => { void read.refetch() }} />
  if (!read.data || read.data.length === 0) return <NothingHere>No comparison data for these models</NothingHere>
  return <ComparisonTable models={read.data} />
}

/** The models being compared. */
function ChosenModels({ routes }: { readonly routes: readonly ModelRoute[] }) {
  if (routes.length === 0) return null
  return (
    <ul aria-label="Models compared" className="m-0 flex min-w-0 list-none flex-wrap gap-2 p-0">
      {routes.map((route) => (
        <li key={comparisonKey(route)} className="min-w-0">
          <Badge variant="secondary" className="max-w-full font-mono text-xs"><span className="truncate">{shortenModelName(route.model_id)}</span></Badge>
        </li>
      ))}
    </ul>
  )
}

interface ModelComparisonProps {
  readonly compared: ComparedRoutes
  /** The page's period, as the server names it. */
  readonly period: string
  readonly opening: CardOpening
}

export function ModelComparison({ compared, period, opening }: ModelComparisonProps) {
  const { routes, setRoutes, modelIds } = compared
  const read = useModelComparison(modelIds, period)
  const failed = routes.length > 0 && read.isError && !read.data
  return (
    <SettingsCard
      testId="costs-comparison" title="Model Comparison" description="Up to 4 models side by side: their price, their speed and what they cost you."
      summary={failed ? NOT_READ : comparisonLine(routes)} {...opening}
    >
      <div className="min-w-0 space-y-3 py-2">
        <div className="flex flex-wrap items-center gap-3">
          <ChosenModels routes={routes} />
          <ModelComparisonPicker routes={routes} onChange={setRoutes} />
        </div>
        <ComparisonBody read={read} none={routes.length === 0} />
      </div>
    </SettingsCard>
  )
}
