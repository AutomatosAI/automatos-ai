'use client'

import Link from 'next/link'
import { DollarSign, Loader2, TrendingUp, TrendingDown } from 'lucide-react'
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  Tooltip,
  XAxis,
} from 'recharts'
import { COSTS_HREF } from '@/components/command-center/costs-link'
import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { useCostTracker } from '@/hooks/use-kpi-api'
import { cn } from '@/lib/utils'
import { NotLoadedDash, WidgetNotLoaded, readFailed } from './widget-read-state'

/** PRD-315 D7: Analytics breaks the spend down, by agent among the rest; this widget says the total and links there. */
const ALL_COSTS = 'See every cost in Analytics'

function CustomTooltip({ active, payload, label }: any) {
  if (!active || !payload?.[0]) return null
  return (
    <div className="bg-card border border-border rounded-lg px-3 py-2 text-xs shadow-lg">
      <p className="text-muted-foreground">{label}</p>
      <p className="font-medium">${payload[0].value.toFixed(4)}</p>
    </div>
  )
}

interface CostTrackerWidgetProps {
  period: string
  className?: string
  enabled?: boolean
}

/** The change since the last period, toned; a muted dash when the read failed (PRD-292 US-205), never "0%". */
function ChangeBadge({ failed, changePct }: { failed: boolean; changePct: number }) {
  if (failed) return <NotLoadedDash />
  return (
    <div className="flex items-center gap-1 text-xs">
      {changePct !== 0 && (
        changePct > 0 ? (
          <TrendingUp className="w-3 h-3 text-destructive" />
        ) : (
          <TrendingDown className="w-3 h-3 text-success" />
        )
      )}
      <span className={cn(
        'font-medium',
        changePct > 0 ? 'text-destructive' : changePct < 0 ? 'text-success' : 'text-muted-foreground'
      )}>
        {changePct > 0 ? '+' : ''}{changePct}%
      </span>
    </div>
  )
}

export function CostTrackerWidget({ period, className, enabled = true }: CostTrackerWidgetProps) {
  const query = useCostTracker(period, { enabled })
  const { data, isLoading } = query
  const loading = enabled && isLoading
  const failed = enabled && readFailed(query)

  const totalCost = data?.total_cost ?? 0
  const changePct = data?.change_pct ?? 0
  const trend = data?.daily_trend ?? []

  return (
    <div className={cn('h-full flex flex-col', className)}>
      <div className="flex items-center justify-between px-4 py-3 border-b border-border/50">
        <div className="flex items-center gap-2">
          <DollarSign className="w-4 h-4 text-success" />
          <h3 className="text-sm font-semibold">Cost Tracker</h3>
        </div>
        {!loading && <ChangeBadge failed={failed} changePct={changePct} />}
      </div>

      <div className="flex-1 px-4 py-3 space-y-3 overflow-y-auto">
        {loading ? (
          <div className="flex items-center justify-center h-full">
            <Loader2 className="w-5 h-5 animate-spin text-muted-foreground" />
          </div>
        ) : failed ? (
          <WidgetNotLoaded what="Spend" />
        ) : totalCost === 0 && trend.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-muted-foreground gap-2">
            <DollarSign className="w-8 h-8 opacity-40" />
            <p className="text-xs">No cost data yet</p>
          </div>
        ) : (
          <>
            {/* Big number */}
            <div className="text-center">
              <span className="text-3xl font-bold">${totalCost.toFixed(2)}</span>
              <p className="text-[10px] text-muted-foreground mt-0.5">Total spend ({period})</p>
            </div>

            {/* Sparkline */}
            {trend.length > 1 && (
              <div className="h-[80px]">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={trend}>
                    <defs>
                      <linearGradient id="costGradient" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="hsl(var(--success))" stopOpacity={0.3} />
                        <stop offset="95%" stopColor="hsl(var(--success))" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <XAxis dataKey="date" hide />
                    <Tooltip content={<CustomTooltip />} />
                    <Area
                      type="monotone"
                      dataKey="cost"
                      stroke="hsl(var(--success))"
                      fill="url(#costGradient)"
                      strokeWidth={1.5}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            )}

            <div className="text-center">
              <Link href={COSTS_HREF} className={cn('inline-flex items-center text-xs text-primary underline-offset-2 hover:underline', FOCUS_RING, TOUCH_TARGET)}>
                {ALL_COSTS}
              </Link>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
