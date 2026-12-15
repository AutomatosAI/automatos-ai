'use client'

/**
 * PRD-309 Wave 3 — Single alert row card for `/dashboards/alerts` with deep links to
 * the originating dashboard, Board Task, War Room, and EU AI Act Art. 50 provenance pill.
 */
import Link from 'next/link'
import { AlertTriangle, CheckCircle2, ExternalLink, Sparkles } from 'lucide-react'

import { dashboardHref } from '@/components/dashboards/page/hrefs'
import { AI_ASSISTED_TRIAGE } from '@/lib/dashboards/labels'
import type { WorkspaceAlert } from '@/lib/dashboards/types'

function readMeta(alert: WorkspaceAlert, key: string): string | null {
  const fromAnnotations = alert.annotations[key]
  if (typeof fromAnnotations === 'string' && fromAnnotations.trim()) return fromAnnotations.trim()
  if (typeof fromAnnotations === 'number') return String(fromAnnotations)
  const fromLabels = alert.labels[key]
  if (typeof fromLabels === 'string' && fromLabels.trim()) return fromLabels.trim()
  if (typeof fromLabels === 'number') return String(fromLabels)
  return null
}

function severityClasses(severity: string): string {
  const norm = severity.toLowerCase()
  if (norm === 'critical') return 'bg-destructive/15 text-destructive'
  if (norm === 'warn' || norm === 'warning') return 'bg-secondary text-warning-ink'
  return 'bg-muted text-muted-foreground'
}

function formatIso(iso: string | null): string | null {
  if (!iso) return null
  const parsed = new Date(iso)
  return Number.isNaN(parsed.getTime()) ? iso : parsed.toLocaleString()
}

export function WorkspaceAlertCard({ alert }: { readonly alert: WorkspaceAlert }) {
  const dashboardId = readMeta(alert, 'dashboard_id')
  const taskId = readMeta(alert, 'task_id')
  const roomId = readMeta(alert, 'room_id') || readMeta(alert, 'war_room_id')
  const summary = readMeta(alert, 'summary') || readMeta(alert, 'description')
  const isAiTriaged = Boolean(taskId || roomId || readMeta(alert, 'source') === 'dashboard_threshold')
  const startedLabel = formatIso(alert.starts_at || alert.created_at)
  const resolvedLabel = formatIso(alert.resolved_at)

  return (
    <li
      data-testid={`workspace-alert-${alert.id}`}
      className="flex flex-col gap-2.5 rounded-xl border border-border bg-card p-4 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          {alert.status === 'firing' ? (
            <AlertTriangle className="h-4 w-4 text-destructive" aria-hidden />
          ) : (
            <CheckCircle2 className="h-4 w-4 text-success" aria-hidden />
          )}
          <span className="text-sm font-semibold text-foreground">{alert.alertname}</span>
          <span className={`rounded px-1.5 py-0.5 font-mono text-[10.5px] uppercase ${alert.status === 'firing' ? 'bg-destructive/15 text-destructive' : 'bg-secondary text-success'}`}>
            {alert.status}
          </span>
          <span className={`rounded px-1.5 py-0.5 font-mono text-[10.5px] uppercase ${severityClasses(alert.severity)}`}>
            {alert.severity}
          </span>
          {isAiTriaged && (
            <span
              data-testid="alert-ai-provenance-pill"
              className="inline-flex items-center gap-1 rounded-full border border-border bg-muted px-2 py-0.5 text-[10.5px] font-medium text-muted-foreground"
            >
              <Sparkles className="h-3 w-3" aria-hidden />
              {AI_ASSISTED_TRIAGE}
            </span>
          )}
        </div>
        {startedLabel && <span className="font-mono text-[11px] text-muted-foreground">Started {startedLabel}</span>}
      </div>

      {summary && <p className="m-0 text-xs text-foreground">{summary}</p>}

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px] text-muted-foreground">
        <div className="flex flex-wrap items-center gap-2">
          {alert.service && <span>Service: <strong className="font-medium text-foreground">{alert.service}</strong></span>}
          {alert.instance && <span className="font-mono">{alert.instance}</span>}
          {resolvedLabel && <span>Resolved {resolvedLabel}</span>}
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {dashboardId && (
            <Link href={dashboardHref(dashboardId)} className="inline-flex items-center gap-1 text-primary hover:underline">
              Open Dashboard <ExternalLink className="h-3 w-3" aria-hidden />
            </Link>
          )}
          {taskId && (
            <Link href={`/board?task=${encodeURIComponent(taskId)}`} className="inline-flex items-center gap-1 text-primary hover:underline">
              Board Task #{taskId} <ExternalLink className="h-3 w-3" aria-hidden />
            </Link>
          )}
          {roomId && (
            <Link href={`/war-rooms/${encodeURIComponent(roomId)}`} className="inline-flex items-center gap-1 text-primary hover:underline">
              War Room <ExternalLink className="h-3 w-3" aria-hidden />
            </Link>
          )}
        </div>
      </div>
    </li>
  )
}
