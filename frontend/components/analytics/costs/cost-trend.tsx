'use client'

import { useMemo } from 'react'
import { BarChart3 } from 'lucide-react'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import { Skeleton } from '@/components/ui/skeleton'
import { formatMoney } from '@/lib/analytics-figures'
import { FiguresFailed } from '../read-failed'
import type { CostData, DailyCostRead } from './cost-data'
import { axisTop, legendOf, trendOf, type Trend } from './cost-series'
import { totalLine } from './spend-lines'

const AXIS_TICK = { fontSize: 11, fill: 'hsl(var(--muted-foreground))' }
const CHART_MARGIN = { top: 5, right: 10, left: 0, bottom: 0 }
const CHART_HEIGHT = 'h-64 md:h-80'
const AXIS_WIDTH = 60
const AXIS_MARKS = 5

function dayText(day: string): string {
  const date = new Date(day)
  return `${date.getMonth() + 1}/${date.getDate()}`
}

interface TipEntry {
  readonly dataKey?: string | number
  readonly name?: string
  readonly value?: number
  readonly color?: string
}

interface TrendTipProps {
  readonly active?: boolean
  readonly payload?: readonly TipEntry[]
  readonly label?: string
}

/** The day under the pointer: what each model cost, the most first. */
function TrendTip({ active, payload, label }: TrendTipProps) {
  if (!active || !payload?.length) return null
  const spent = payload.filter((entry) => (entry.value ?? 0) > 0).sort((a, b) => (b.value ?? 0) - (a.value ?? 0))
  return (
    <div className="rounded-xl border border-border/50 bg-card/95 px-4 py-3 shadow-2xl backdrop-blur-lg">
      <p className="mb-2 text-xs font-medium text-muted-foreground">{label}</p>
      <div className="space-y-2">
        {spent.map((entry) => (
          <div key={entry.dataKey} className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: entry.color }} />
              <span className="text-xs text-foreground">{entry.name}</span>
            </div>
            <span className="font-mono text-xs font-medium">{formatMoney(entry.value)}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

const gradientId = (index: number) => `cost-trend-${index}`

function TrendChart({ trend }: { readonly trend: Trend }) {
  return (
    <div className={CHART_HEIGHT} data-testid="cost-trend-chart">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={trend.days} margin={CHART_MARGIN}>
          <defs>
            {trend.series.map(({ key, colour }, index) => (
              <linearGradient key={key} id={gradientId(index)} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={colour} stopOpacity={0.3} />
                <stop offset="100%" stopColor={colour} stopOpacity={0.02} />
              </linearGradient>
            ))}
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" strokeOpacity={0.3} vertical={false} />
          <XAxis dataKey="date" axisLine={false} tickLine={false} tick={AXIS_TICK} tickFormatter={dayText} />
          <YAxis
            axisLine={false} tickLine={false} tick={AXIS_TICK} width={AXIS_WIDTH} tickCount={AXIS_MARKS}
            tickFormatter={(value: number) => formatMoney(value)} domain={[0, axisTop(trend)]}
          />
          <Tooltip content={<TrendTip />} />
          {trend.series.map(({ key, label, colour }, index) => (
            <Area
              key={key} type="monotone" dataKey={key} name={label} stroke={colour} strokeWidth={2} fill={`url(#${gradientId(index)})`}
              // One day alone has no line: its dot is all there is to see.
              dot={trend.days.length === 1} activeDot={{ r: 4, strokeWidth: 2, fill: 'hsl(var(--card))' }}
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}

function TrendLegend({ trend }: { readonly trend: Trend }) {
  const { shown, rest } = legendOf(trend)
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 px-1 pt-3">
      {shown.map(({ key, label, colour }) => (
        <div key={key} className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: colour }} />
          <span className="text-xs text-muted-foreground">{label}</span>
        </div>
      ))}
      {rest.length > 0 && (
        <span
          className="rounded-full border border-border/50 bg-secondary/40 px-2 py-0.5 text-xs text-muted-foreground"
          title={rest.map(({ label }) => label).join(', ')}
        >
          +{rest.length} more
        </span>
      )}
    </div>
  )
}

function NoTrend() {
  return (
    <div className={`${CHART_HEIGHT} flex flex-col items-center justify-center text-center`}>
      <BarChart3 className="mb-3 h-12 w-12 text-muted-foreground/30" aria-hidden="true" />
      <p className="m-0 text-sm text-muted-foreground">No cost data for this period</p>
      <p className="mt-1 text-xs text-muted-foreground">Run some chats with agents to generate usage data</p>
    </div>
  )
}

function TrendBody({ daily, trend }: { readonly daily: DailyCostRead; readonly trend: Trend }) {
  if (daily.isLoading) return <Skeleton className={`${CHART_HEIGHT} w-full rounded-xl`} />
  if (daily.isError && !daily.data) return <FiguresFailed what="The cost by model" onRetry={() => { void daily.refetch() }} />
  if (trend.series.length === 0) return <NoTrend />
  return <><TrendChart trend={trend} /><TrendLegend trend={trend} /></>
}

interface CostTrendProps {
  readonly data: CostData
  readonly daily: DailyCostRead
  readonly days: number
}

/** The total for the period and the cost of each day: what most people open the page for, so it never folds. */
export function CostTrend({ data, daily, days }: CostTrendProps) {
  const trend = useMemo(() => trendOf(daily.data, data.costTrend), [daily.data, data.costTrend])
  return (
    <SettingsCard
      alwaysOpen testId="costs-trend" title="Cost by Model Over Time"
      // Left out when it could not be read: the line above the figures says so.
      description={data.failed.summary ? undefined : totalLine(data.summary, days)}
    >
      <div className="min-w-0 pb-3 pt-2"><TrendBody daily={daily} trend={trend} /></div>
    </SettingsCard>
  )
}
