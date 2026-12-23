'use client'

import { AlertTriangle, CheckCircle2, MessageSquare, Zap } from 'lucide-react'

import type { StatItem } from '@/components/shared/stats-bar'
import {
  useErrorsBySubsystem,
  useMissionSuccessRate,
  useWidgetEngagement,
  useWorkspaceActivation,
} from '@/hooks/use-analytics-api'

type Activation = ReturnType<typeof useWorkspaceActivation>['data']
type MissionRate = ReturnType<typeof useMissionSuccessRate>['data']
type Errors = ReturnType<typeof useErrorsBySubsystem>['data']
type Widget = ReturnType<typeof useWidgetEngagement>['data']

function activationItem(activation: Activation): StatItem {
  const completedMissions = activation?.completed_missions ?? 0
  return {
    label: 'Activation',
    value: completedMissions > 0 ? completedMissions : '—',
    change: activation?.activated ? 'Reached first value' : 'Awaiting first value',
    icon: Zap,
    iconColor: 'text-primary',
  }
}

function missionItem(mission: MissionRate): StatItem {
  // The rate is of the finished ones (PRD-315 3.2), so the count beside it is of them too.
  const finished = mission?.finished_executions ?? 0
  const noRate = (mission?.total_executions ?? 0) > 0 ? 'None finished yet' : 'No missions yet'
  return {
    label: 'Mission success rate',
    value: finished > 0 ? `${Math.round(mission?.value ?? 0)}%` : '—',
    change: finished > 0 ? `${mission?.successful_executions ?? 0} of ${finished} finished` : noRate,
    icon: CheckCircle2,
    iconColor: 'text-[hsl(var(--success))]',
  }
}

function errorsItem(errors: Errors): StatItem {
  // The failed runs and tasks the Activity tab lists for the same day (PRD-315 3.1), not the server's error log.
  const errorTotal = errors?.failures?.total ?? 0
  return {
    label: 'Errors',
    value: errorTotal,
    change: errorTotal > 0 ? 'Failed runs and tickets · 24h' : 'None · 24h',
    icon: AlertTriangle,
    iconColor: errorTotal > 0 ? 'text-destructive' : 'text-[hsl(var(--success))]',
  }
}

function widgetItem(widget: Widget): StatItem {
  const widgetSessions = widget?.sessions ?? 0
  const widgetEvents = widget?.by_event_type?.reduce((sum, ev) => sum + ev.count, 0) ?? 0
  return {
    label: 'Widget engagement',
    value: widgetSessions,
    change: widgetSessions > 0 ? `${widgetEvents} events · 7d` : 'No widget activity',
    icon: MessageSquare,
    iconColor: 'text-[hsl(var(--info))]',
  }
}

/** The card as a failed read shows it (PRD-292 §4.7): a muted dash, never a 0 or a healthy colour. */
export function failedVital(item: StatItem): StatItem {
  return { ...item, value: '—', change: 'Not available', iconColor: 'text-muted-foreground' }
}

interface VitalRead {
  readonly isError: boolean
  readonly data?: unknown
}

/**
 * The card of a read: its failed form when the read failed with nothing to show, and none at all when the read
 * answered that there is nothing to measure yet (PRD-315 4.9). A card still being read is drawn as before.
 */
function vital(read: VitalRead, item: StatItem, noData: boolean): StatItem[] {
  if (read.data === undefined) return [read.isError ? failedVital(item) : item]
  return noData ? [] : [item]
}

/**
 * PRD-142 Wave 0 (US-007) — "Is it working?" workspace vitals over the real measurement endpoints (ws_router,
 * matching is-it-working-strip.tsx), the Classic Command Center's second row of number cards. Per-primitive health
 * is not among them: this style reads no figure for it, and a card with no data is left out (PRD-315 4.9). Errors
 * always has one: none is an answer. A failed read shows a muted dash (PRD-292 §4.7).
 */
export function useClassicVitals(): StatItem[] {
  const activation = useWorkspaceActivation()
  const mission = useMissionSuccessRate()
  const errors = useErrorsBySubsystem('24h')
  const widget = useWidgetEngagement('7d')
  const started = activation.data?.activated === true || (activation.data?.completed_missions ?? 0) > 0
  return [
    ...vital(activation, activationItem(activation.data), !started),
    ...vital(mission, missionItem(mission.data), !mission.data?.total_executions),
    ...vital(errors, errorsItem(errors.data), false),
    ...vital(widget, widgetItem(widget.data), !widget.data?.sessions),
  ]
}
