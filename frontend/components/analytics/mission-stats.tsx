'use client'

import { Activity, CheckCircle, ChefHat, Clock, GitBranch, Zap } from 'lucide-react'

import { StatsBar, type StatItem } from '@/components/shared/stats-bar'
import type { useWorkflowAnalytics } from '@/hooks/use-unified-analytics'
import { DASH, formatPercent, unlessUnread } from '@/lib/analytics-figures'

type MissionData = ReturnType<typeof useWorkflowAnalytics>['data']

const PERCENT = 100
const MINUTES_PER_HOUR = 60
const SECONDS_PER_MINUTE = 60
const ALL_TIME = 'all time'

/** An average duration in the unit it reads best in: "45 s", "12 min", "2.5 h"; a dash when no Mission completed. */
export function missionDuration(minutes: number | null | undefined): string {
  if (minutes == null) return DASH
  if (minutes < 1) return `${Math.round(minutes * SECONDS_PER_MINUTE)} s`
  return minutes < MINUTES_PER_HOUR ? `${Math.round(minutes)} min` : `${(minutes / MINUTES_PER_HOUR).toFixed(1)} h`
}

function missionStats(data: MissionData, days: number): StatItem[] {
  const unread = data?.failed.missionStats
  const missions = data?.missions
  const period = `last ${days} days`
  return [
    { label: 'Missions', value: unlessUnread(unread, missions?.total ?? 0), change: period,
      icon: GitBranch, iconColor: 'text-primary', globalIconKey: 'global_workflow' },
    { label: 'Completed', value: unlessUnread(unread, missions?.completed ?? 0),
      change: `of ${unlessUnread(unread, missions?.finished ?? 0)} finished`,
      icon: Activity, iconColor: 'text-[hsl(var(--info))]', globalIconKey: 'global_activity' },
    { label: 'Success Rate', value: unlessUnread(unread, formatPercent(missions?.successRate)), change: period,
      icon: CheckCircle, iconColor: 'text-[hsl(var(--success))]', globalIconKey: 'global_performance' },
    { label: 'Avg Duration', value: unlessUnread(unread, missionDuration(missions?.avgDurationMinutes)), change: period,
      icon: Clock, iconColor: 'text-[hsl(var(--agent))]' },
  ]
}

/** The period's Missions, from the server's one count (PRD-315 3.2): Playbook runs are in none of these. */
export function MissionStats({ data, days }: { readonly data: MissionData; readonly days: number }) {
  return <StatsBar stats={missionStats(data, days)} />
}

function playbookStats(data: MissionData): StatItem[] {
  const unread = data?.failed.playbookStats
  const summary = data?.recipeSummary
  return [
    { label: 'Total Playbooks', value: unlessUnread(unread, summary?.totalRecipes ?? 0),
      icon: ChefHat, iconColor: 'text-primary', globalIconKey: 'global_recipe' },
    { label: 'Playbook Runs', value: unlessUnread(unread, summary?.totalExecutions ?? 0), change: ALL_TIME,
      icon: Activity, iconColor: 'text-[hsl(var(--info))]', globalIconKey: 'global_activity' },
    { label: 'Avg Quality', value: unlessUnread(unread, formatPercent((summary?.avgQualityScore ?? 0) * PERCENT)), change: ALL_TIME,
      icon: CheckCircle, iconColor: 'text-[hsl(var(--success))]', globalIconKey: 'global_performance' },
    { label: 'Avg Success Rate', value: unlessUnread(unread, formatPercent(summary?.avgSuccessRate ?? 0)), change: ALL_TIME,
      icon: Zap, iconColor: 'text-[hsl(var(--agent))]', globalIconKey: 'global_performance' },
  ]
}

/** The Playbooks and their runs, counted apart from the Missions above. */
export function PlaybookStats({ data }: { readonly data: MissionData }) {
  return <StatsBar stats={playbookStats(data)} />
}
