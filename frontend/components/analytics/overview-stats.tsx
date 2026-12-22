'use client'

import { Bot, DollarSign, FileText, GitBranch } from 'lucide-react'

import { StatsBar, type StatItem } from '@/components/shared/stats-bar'
import { DOCUMENTS_LABEL } from '@/hooks/unified-analytics/documents'
import type { useAnalyticsOverview } from '@/hooks/use-unified-analytics'
import { formatMoney, formatPercent, unlessUnread } from '@/lib/analytics-figures'
import { DocumentsNote } from './documents-note'

type Overview = NonNullable<ReturnType<typeof useAnalyticsOverview>['data']>

const STORAGE_DECIMALS = 1

/** The Missions made in the period, and the success rate of the finished ones: the server's one count (PRD-315 3.2). */
function missionsStat(missions: Overview['missions'] | undefined, unread: boolean | undefined, days: number): StatItem {
  const rate = missions?.successRate ?? null
  const success = rate === null ? 'none finished yet' : `${formatPercent(rate)} success rate`
  return {
    label: `Missions · last ${days} days`,
    value: unlessUnread(unread, missions?.total ?? 0),
    change: unlessUnread(unread, success),
    icon: GitBranch,
    iconColor: 'text-[hsl(var(--info))]',
    globalIconKey: 'global_workflow',
  }
}

/** llm_usage for the period: API routes priced, free routes and Claude Code sessions at $0 (counted, not billed). */
function costStat(overview: Overview | undefined): StatItem {
  const cost = overview?.cost
  const change = cost?.changePercent ?? null
  const projected = `${formatMoney(cost?.projectedMonthly ?? 0)}/mo projected`
  return {
    label: 'LLM Cost',
    value: unlessUnread(overview?.failed.spend, formatMoney(cost?.currentPeriod ?? 0)),
    change: unlessUnread(
      overview?.failed.projection,
      change === null ? projected : `${change > 0 ? '+' : ''}${formatPercent(change)} vs previous`,
    ),
    icon: DollarSign,
    iconColor: 'text-[hsl(var(--agent))]',
    globalIconKey: 'global_cost',
  }
}

/** The documents people added; the note under the figures says what is left out (PRD-315 3.3). */
function documentsStat(documents: Overview['documents'] | undefined, unread: boolean | undefined): StatItem {
  return {
    label: DOCUMENTS_LABEL,
    value: unlessUnread(unread, documents?.total ?? 0),
    change: `${unlessUnread(unread, (documents?.storageMb ?? 0).toFixed(STORAGE_DECIMALS))} MB stored`,
    icon: FileText,
    iconColor: 'text-[hsl(var(--success))]',
    globalIconKey: 'global_document',
  }
}

function overviewStats(overview: Overview | undefined, days: number): StatItem[] {
  const failed = overview?.failed
  return [
    {
      label: 'Agents',
      value: unlessUnread(failed?.agents, overview?.agents.total ?? 0),
      change: `${unlessUnread(failed?.agents, overview?.agents.active ?? 0)} active`,
      icon: Bot,
      iconColor: 'text-primary',
      globalIconKey: 'global_agent',
    },
    missionsStat(overview?.missions, failed?.missions, days),
    documentsStat(overview?.documents, failed?.documents),
    costStat(overview),
  ]
}

interface OverviewStatsProps {
  readonly overview: Overview | undefined
  readonly days: number
  readonly loading: boolean
}

export function OverviewStats({ overview, days, loading }: OverviewStatsProps) {
  const stats = overviewStats(overview, days)
  // Nothing is said under a figure that has not been read yet.
  return (
    <div className="space-y-2">
      <StatsBar stats={loading ? stats.map((stat) => ({ ...stat, change: undefined })) : stats} loading={loading} />
      <DocumentsNote agentOutputs={overview?.documents.agentOutputs ?? 0} />
    </div>
  )
}
