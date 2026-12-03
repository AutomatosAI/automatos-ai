'use client'

/**
 * PRD-287 §4.5, section 1 — the Models tab's header: how many models from how many providers this
 * workspace can use. A system admin also reads when the list was last updated and has **Update list**,
 * which refreshes every provider that has a list (R10, K3).
 */
import { Clock, Cpu, Loader2, RefreshCw } from 'lucide-react'

import { ErrorState } from '@/components/shared/error-state'
import { Button } from '@/components/ui/button'
import { Card, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  LIST_NEVER_UPDATED, MODELS_DESCRIPTION, MODELS_TITLE, SUMMARY_FAILED, UPDATE_LIST, UPDATING_LIST, listUpdatedAt,
  usableSummary,
} from './models-copy'
import { lastUpdated, readableTime, usableCount } from './models-summary'
import type { ModelsSummaryAnswer } from './models-summary'
import type { useCatalogSync } from './use-catalog-sync'
import type { ModelsSummary } from './use-models-summary'

type CatalogSync = ReturnType<typeof useCatalogSync>

/** Provider → label, from the providers block and the answer's own labels. */
export function providerLabels(answer: ModelsSummaryAnswer | null): Record<string, string> {
  const fromGroups = Object.fromEntries((answer?.provider_groups ?? []).map((group) => [group.provider, group.label]))
  return { ...(answer?.provider_labels ?? {}), ...fromGroups }
}

function UsableLine({ summary }: { summary: ModelsSummary }) {
  if (summary.failed) return <ErrorState description={SUMMARY_FAILED} onRetry={summary.retry} className="py-2" />
  if (!summary.answer) return <span className="text-sm text-muted-foreground">…</span>
  const count = usableCount(summary.answer)
  return (
    <span className="flex items-center gap-2 text-sm text-foreground" data-testid="models-usable">
      <Cpu className="h-4 w-4 text-primary" aria-hidden="true" />
      {usableSummary(count.models, count.providers)}
    </span>
  )
}

function AdminLine({ answer, sync }: { answer: ModelsSummaryAnswer | null; sync: CatalogSync }) {
  const when = lastUpdated(answer?.last_synced)
  const providers = answer?.syncable ?? []
  return (
    <div className="flex flex-wrap items-center gap-3" data-testid="models-admin-line">
      <span className="flex items-center gap-1.5 text-xs text-muted-foreground" data-testid="models-last-updated">
        <Clock className="h-3.5 w-3.5" aria-hidden="true" />
        {when ? listUpdatedAt(readableTime(when)) : LIST_NEVER_UPDATED}
      </span>
      <Button
        type="button"
        variant="outline"
        size="sm"
        className="rounded-full"
        disabled={sync.isLoading || providers.length === 0}
        onClick={() => sync.mutate({ providers, labels: providerLabels(answer) })}
      >
        {sync.isLoading ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" /> : <RefreshCw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />}
        {sync.isLoading ? UPDATING_LIST : UPDATE_LIST}
      </Button>
    </div>
  )
}

export interface ModelsHeaderProps {
  summary: ModelsSummary
  isSystemAdmin: boolean
  sync: CatalogSync
}

export function ModelsHeader({ summary, isSystemAdmin, sync }: ModelsHeaderProps) {
  return (
    <Card className="glass-card border-border/40" data-testid="models-header">
      <CardHeader className="space-y-3">
        <div>
          <CardTitle className="text-xl">{MODELS_TITLE}</CardTitle>
          <CardDescription className="mt-1">{MODELS_DESCRIPTION}</CardDescription>
        </div>
        <UsableLine summary={summary} />
        {isSystemAdmin && <AdminLine answer={summary.answer} sync={sync} />}
      </CardHeader>
    </Card>
  )
}
