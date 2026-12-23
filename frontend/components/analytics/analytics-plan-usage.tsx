'use client'

import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Progress } from '@/components/ui/progress'
import { Badge } from '@/components/ui/badge'
import { Skeleton } from '@/components/ui/skeleton'
import { Gauge } from 'lucide-react'
import type { PlanUsageItem } from '@/hooks/unified-analytics/plan-usage'
import { formatCount } from '@/lib/analytics-figures'
import { FiguresFailed, SomeFiguresFailed } from './read-failed'

interface PlanUsageData {
  planName: string
  planTier: string
  /** Some of the figures below could not be read; each is a dash. */
  someFailed?: boolean
  usage: Record<string, PlanUsageItem>
}

interface Props {
  data: PlanUsageData | undefined
  isLoading: boolean
  onRetry: () => void
}

function getUsageColor(percentage: number): string {
  if (percentage >= 90) return 'bg-[hsl(var(--destructive))]'
  if (percentage >= 70) return 'bg-[hsl(var(--warning))]'
  return 'bg-[hsl(var(--success))]'
}

function getUsageTextColor(percentage: number): string {
  if (percentage >= 90) return 'text-[hsl(var(--destructive))]'
  if (percentage >= 70) return 'text-[hsl(var(--warning))]'
  return 'text-[hsl(var(--success))]'
}

const FULL = 100

/** How much of the limit is used, from 0 to 100; null with no limit, or when the figure could not be read. */
function percentUsed({ used, limit }: PlanUsageItem): number | null {
  if (limit == null || used == null) return null
  if (limit > 0) return Math.min(FULL, (used / limit) * FULL)
  return used > 0 ? FULL : 0
}

/** "0.35" of a gigabyte stays as it is; a count is shortened. */
function usedText(used: number | null): string {
  return used != null && !Number.isInteger(used) ? String(used) : formatCount(used)
}

export function AnalyticsPlanUsage({ data, isLoading, onRetry }: Props) {
  if (isLoading) {
    return (
      <Card className="glass-card">
        <CardHeader>
          <Skeleton className="h-5 w-32" />
        </CardHeader>
        <CardContent className="space-y-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="space-y-2">
              <Skeleton className="h-4 w-40" />
              <Skeleton className="h-3 w-full" />
            </div>
          ))}
        </CardContent>
      </Card>
    )
  }

  if (!data) {
    return <Card className="glass-card"><FiguresFailed what="Plan usage" onRetry={onRetry} /></Card>
  }

  return (
    <Card className="glass-card">
      <CardHeader>
        <CardTitle className="flex items-center justify-between">
          <span className="flex items-center gap-2">
            <Gauge className="w-5 h-5 text-[hsl(var(--info))]" />
            Plan Usage
          </span>
          <Badge variant="outline" className="text-xs">
            {data.planName} Plan
          </Badge>
        </CardTitle>
      </CardHeader>
      <CardContent>
        <SomeFiguresFailed show={data.someFailed} onRetry={onRetry} className="mb-4" />
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {Object.entries(data.usage).map(([key, item]) => {
            const percentage = percentUsed(item)

            return (
              <div key={key} className="space-y-2 p-3 rounded-lg bg-secondary/20">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-medium">{item.label}</span>
                  <span className="text-sm text-muted-foreground">
                    {usedText(item.used)}
                    {item.limit != null ? ` / ${formatCount(item.limit)}` : ''}
                  </span>
                </div>
                {item.note && <p className="text-xs text-muted-foreground">{item.note}</p>}
                {percentage !== null ? (
                  <>
                    <div className="h-2 rounded-full bg-secondary overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${getUsageColor(percentage)}`}
                        style={{ width: `${percentage}%` }}
                      />
                    </div>
                    <p className={`text-xs ${getUsageTextColor(percentage)}`}>
                      {percentage.toFixed(0)}% used
                    </p>
                  </>
                ) : item.limit == null && (
                  <p className="text-xs text-muted-foreground">
                    No limit set (pilot)
                  </p>
                )}
              </div>
            )
          })}
        </div>
      </CardContent>
    </Card>
  )
}
