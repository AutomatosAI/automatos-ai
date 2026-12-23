'use client'

/**
 * PRD-309 Wave 3 — Single alert row card for `/dashboards/alerts` with observed vs threshold
 * readout, query summary, safe deep links, and EU AI Act Art. 50 provenance pill.
 *
 * PRD-300 dashboards review (LV-7): a "no data" alert (label `alert_kind: no_data`, raised when a watched feed's
 * source failed too many times in a row to check its rule) fires like any alert, and its pill says ALERT_NO_DATA,
 * not "firing", with its own mark.
 *
 * FE-10: the War Room link is the Rooms page's own address, `roomHref` (`/rooms?room=<id>`, which the Rooms page
 * opens; `/rooms/<id>` redirects there). The server writes `task_id` and `room_id` on the alert once its handoff
 * opened them (`telemetry/alert_owed.record_done`), so the links show for a dashboard's own alerts.
 */
import Link from 'next/link'
import { AlertTriangle, CheckCircle2, ExternalLink, Sparkles, WifiOff } from 'lucide-react'

import { dashboardHref } from '@/components/dashboards/page/hrefs'
import { AI_ASSISTED_TRIAGE, ALERT_NO_DATA } from '@/lib/dashboards/labels'
import type { WorkspaceAlert } from '@/lib/dashboards/types'
import { roomHref } from '@/lib/rooms/links'

const SAFE_DASHBOARD_ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/
const RESERVED_DASHBOARD_SLUGS = new Set(['new', 'alerts', 'components'])
const OP_SYMBOLS: Readonly<Record<string, string>> = { gt: '>', gte: '>=', lt: '<', lte: '<=' }
const NO_DATA_KIND = 'no_data'
const FIRING = 'firing'

function readMeta(alert: WorkspaceAlert, key: string): string | null {
  const fromAnnotations = alert.annotations[key]
  if (typeof fromAnnotations === 'string' && fromAnnotations.trim()) return fromAnnotations.trim()
  if (typeof fromAnnotations === 'number') return String(fromAnnotations)
  const fromLabels = alert.labels[key]
  if (typeof fromLabels === 'string' && fromLabels.trim()) return fromLabels.trim()
  if (typeof fromLabels === 'number') return String(fromLabels)
  return null
}

function safeDashboardId(raw: string | null): string | null {
  if (!raw || !SAFE_DASHBOARD_ID.test(raw) || RESERVED_DASHBOARD_SLUGS.has(raw.toLowerCase())) return null
  return raw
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

function StatusMark({ status, noData }: { readonly status: string; readonly noData: boolean }) {
  if (noData) return <WifiOff className="h-4 w-4 text-warning-ink" aria-hidden />
  if (status === FIRING) return <AlertTriangle className="h-4 w-4 text-destructive" aria-hidden />
  return <CheckCircle2 className="h-4 w-4 text-success" aria-hidden />
}

function statusPillClass(status: string, noData: boolean): string {
  if (noData) return 'bg-secondary text-warning-ink'
  return status === FIRING ? 'bg-destructive/15 text-destructive' : 'bg-secondary text-success'
}

function formatThresholdLine(alert: WorkspaceAlert): string | null {
  const observed = readMeta(alert, 'observed_value')
  const threshold = readMeta(alert, 'threshold')
  if (observed === null && threshold === null) return null
  const rawOp = (readMeta(alert, 'op') || '').toLowerCase()
  const op = OP_SYMBOLS[rawOp] ?? rawOp
  if (observed !== null && threshold !== null) {
    return `Observed ${observed}${op ? ` ${op} ` : ' vs '}threshold ${threshold}`
  }
  return observed !== null ? `Observed ${observed}` : `Threshold ${threshold}`
}

export function WorkspaceAlertCard({ alert }: { readonly alert: WorkspaceAlert }) {
  const dashboardId = safeDashboardId(readMeta(alert, 'dashboard_id'))
  const taskId = readMeta(alert, 'task_id')
  const roomId = readMeta(alert, 'room_id') || readMeta(alert, 'war_room_id')
  const onFire = (readMeta(alert, 'on_fire') || '').toLowerCase()
  const summary = readMeta(alert, 'summary') || readMeta(alert, 'description')
  const queryText = readMeta(alert, 'query') || readMeta(alert, 'metric')
  const thresholdLine = formatThresholdLine(alert)
  const isAiTriaged = Boolean(taskId || roomId || onFire === 'create_task' || onFire === 'open_war_room')
  const startedLabel = formatIso(alert.starts_at || alert.created_at)
  const resolvedLabel = formatIso(alert.resolved_at)
  const noData = alert.status === FIRING && readMeta(alert, 'alert_kind') === NO_DATA_KIND

  return (
    <li
      data-testid={`workspace-alert-${alert.id}`}
      className="flex flex-col gap-2.5 rounded-xl border border-border bg-card p-4 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusMark status={alert.status} noData={noData} />
          <span className="text-sm font-semibold text-foreground">{alert.alertname}</span>
          <span
            data-testid="alert-status-pill"
            className={`rounded px-1.5 py-0.5 font-mono text-[10.5px] uppercase ${statusPillClass(alert.status, noData)}`}
          >
            {noData ? ALERT_NO_DATA : alert.status}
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

      {(thresholdLine || queryText) && (
        <div
          data-testid="alert-threshold-summary"
          className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md bg-muted/50 px-2.5 py-1.5 font-mono text-[11px] text-muted-foreground"
        >
          {thresholdLine && <span className="font-medium text-foreground">{thresholdLine}</span>}
          {queryText && <span className="truncate">{queryText}</span>}
        </div>
      )}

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
            <Link href={`/command-center/board?task_id=${encodeURIComponent(taskId)}`} className="inline-flex items-center gap-1 text-primary hover:underline">
              Board ticket #{taskId} <ExternalLink className="h-3 w-3" aria-hidden />
            </Link>
          )}
          {roomId && (
            <Link href={roomHref(roomId)} className="inline-flex items-center gap-1 text-primary hover:underline">
              War Room <ExternalLink className="h-3 w-3" aria-hidden />
            </Link>
          )}
        </div>
      </div>
    </li>
  )
}
