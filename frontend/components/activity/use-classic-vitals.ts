'use client'

import { AlertTriangle, Boxes, CheckCircle2, MessageSquare, Zap } from 'lucide-react'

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
    change: errorTotal > 0 ? 'Failed runs and tasks · 24h' : 'None · 24h',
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

/** `item`, or its failed form when its read failed with nothing to show. */
function unlessFailed(read: { isError: boolean; data?: unknown }, item: StatItem): StatItem {
  return read.isError && read.data === undefined ? failedVital(item) : item
}

const PRIMITIVES_ITEM: StatItem = {
  label: 'Per-primitive health',
  value: '—',
  change: 'Not yet measured',
  icon: Boxes,
  iconColor: 'text-muted-foreground',
}

/**
 * PRD-142 Wave 0 (US-007) — "Is it working?" workspace vitals over the real measurement endpoints (ws_router,
 * matching is-it-working-strip.tsx), the Classic Command Center's second row of number cards. Per-primitive health
 * (US-006) has no honest data source yet and renders as an explicit placeholder. Moved out of activity-page.tsx
 * (PRD-292), so the page stays within the component size limit; a failed read shows a muted dash (§4.7).
 */
export function useClassicVitals(): StatItem[] {
  const activation = useWorkspaceActivation()
  const mission = useMissionSuccessRate()
  const errors = useErrorsBySubsystem('24h')
  const widget = useWidgetEngagement('7d')
  return [
    unlessFailed(activation, activationItem(activation.data)),
    unlessFailed(mission, missionItem(mission.data)),
    unlessFailed(errors, errorsItem(errors.data)),
    unlessFailed(widget, widgetItem(widget.data)),
    PRIMITIVES_ITEM,
  ]
}
