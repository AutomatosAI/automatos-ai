'use client'

import { useState } from 'react'
import {
  CreditCard,
  RefreshCw,
  Clock,
  CalendarDays,
  Calendar,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { useSystemRole } from '@/contexts/role-context'
import { useOpenRouterCredits, useOpenRouterKeyInfo, useTriggerOpenRouterSync } from '@/hooks/use-unified-analytics'
import { formatMoney } from '@/lib/analytics-figures'
import { FiguresFailed, SomeFiguresFailed } from './read-failed'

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

export function AnalyticsOpenRouterCredits() {
  const { isSuperAdmin } = useSystemRole()
  const { data: credits, isLoading: creditsLoading, refetch: readCredits } = useOpenRouterCredits()
  const { data: keyInfo, isLoading: keyInfoLoading, isError: keyInfoFailed, refetch: readKeyInfo } = useOpenRouterKeyInfo()
  const syncMutation = useTriggerOpenRouterSync()

  const isLoading = creditsLoading || keyInfoLoading

  // No OpenRouter key configured — the card has nothing to say (keys live in Settings)
  if (!isLoading && credits === null) return null

  if (isLoading) {
    return (
      <Card className="glass-card">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <CreditCard className="w-5 h-5 text-[hsl(var(--agent))]" />
            OpenRouter Credits
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <Skeleton className="h-8 w-32" />
          <Skeleton className="h-3 w-full" />
          <div className="grid grid-cols-3 gap-4">
            {Array.from({ length: 3 }).map((_, i) => (
              <Skeleton key={i} className="h-16 w-full" />
            ))}
          </div>
        </CardContent>
      </Card>
    )
  }

  // Not read (a key that is not set up answers null, above): never a balance of zero.
  if (!credits) {
    return (
      <Card className="glass-card">
        <FiguresFailed what="The OpenRouter balance" onRetry={() => { void readCredits() }} />
      </Card>
    )
  }

  const totalCredits = credits.total_credits ?? 0
  const totalUsage = credits.total_usage ?? 0
  const remaining = totalCredits - totalUsage
  const usagePercent = totalCredits > 0
    ? Math.min(100, (totalUsage / totalCredits) * 100)
    : 0

  return (
    <Card className="glass-card">
      <CardHeader>
        <CardTitle className="flex items-center justify-between">
          <span className="flex items-center gap-2">
            <CreditCard className="w-5 h-5 text-[hsl(var(--agent))]" />
            OpenRouter Credits
          </span>
          {isSuperAdmin && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => syncMutation.mutate()}
              disabled={syncMutation.isLoading}
            >
              <RefreshCw className={`w-4 h-4 mr-2 ${syncMutation.isLoading ? 'animate-spin' : ''}`} />
              {syncMutation.isLoading ? 'Syncing...' : 'Sync Activity'}
            </Button>
          )}
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        <SomeFiguresFailed show={keyInfoFailed && !keyInfo} onRetry={() => { void readKeyInfo() }} />
        {/* Credits Balance — a key with no prepaid credits reports zeros; then only the usage below is meaningful */}
        {totalCredits > 0 && (
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-2xl font-bold">{formatMoney(remaining)}</p>
              <p className="text-xs text-muted-foreground">Remaining Balance</p>
            </div>
            <div className="text-right">
              <p className="text-sm text-muted-foreground">
                {formatMoney(totalUsage)} used of {formatMoney(totalCredits)}
              </p>
            </div>
          </div>

          {/* Progress bar */}
          {totalCredits > 0 && (
            <div className="space-y-1">
              <div className="h-3 rounded-full bg-secondary overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${getUsageColor(usagePercent)}`}
                  style={{ width: `${usagePercent}%` }}
                />
              </div>
              <p className={`text-xs ${getUsageTextColor(usagePercent)}`}>
                {usagePercent.toFixed(1)}% of credits used
              </p>
            </div>
          )}
        </div>
        )}

        {/* Usage Breakdown — what OpenRouter itself reports for this key */}
        {keyInfo && (
          <div className="space-y-2">
          <p className="text-xs text-muted-foreground">OpenRouter reports for this key (its own accounting)</p>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="p-3 rounded-lg bg-secondary/20">
              <div className="flex items-center gap-2 mb-1">
                <Clock className="w-4 h-4 text-[hsl(var(--info))]" />
                <span className="text-xs text-muted-foreground">Daily</span>
              </div>
              <p className="text-sm font-medium">{formatMoney(keyInfo.usage_daily)}</p>
            </div>
            <div className="p-3 rounded-lg bg-secondary/20">
              <div className="flex items-center gap-2 mb-1">
                <CalendarDays className="w-4 h-4 text-[hsl(var(--success))]" />
                <span className="text-xs text-muted-foreground">Weekly</span>
              </div>
              <p className="text-sm font-medium">{formatMoney(keyInfo.usage_weekly)}</p>
            </div>
            <div className="p-3 rounded-lg bg-secondary/20">
              <div className="flex items-center gap-2 mb-1">
                <Calendar className="w-4 h-4 text-primary" />
                <span className="text-xs text-muted-foreground">Monthly</span>
              </div>
              <p className="text-sm font-medium">{formatMoney(keyInfo.usage_monthly)}</p>
            </div>
          </div>
          </div>
        )}

        {/* Limit Info */}
        {keyInfo?.limit_remaining !== null && keyInfo?.limit_remaining !== undefined && (
          <div className="text-xs text-muted-foreground border-t border-border/50 pt-3">
            Rate limit remaining: {formatMoney(keyInfo.limit_remaining)}
            {keyInfo.is_free_tier && (
              <span className="ml-2 text-[hsl(var(--warning))]">(Free tier)</span>
            )}
          </div>
        )}

        {/* Sync result feedback */}
        {syncMutation.isSuccess && (
          <div className="text-xs text-[hsl(var(--success))] border-t border-border/50 pt-3">
            Synced {syncMutation.data.synced} records
            {syncMutation.data.skipped > 0 && ` (${syncMutation.data.skipped} skipped)`}
          </div>
        )}
        {syncMutation.isError && (
          <div className="text-xs text-[hsl(var(--destructive))] border-t border-border/50 pt-3">
            Sync failed: {syncMutation.error.message}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
