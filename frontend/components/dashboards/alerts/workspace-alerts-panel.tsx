'use client'

/**
 * PRD-309 Wave 3 — Dedicated `/dashboards/alerts` workspace alerts history panel.
 * Visible to `workspace:manage` users, filtering `all` | `firing` | `resolved` and severity.
 */
import Link from 'next/link'
import { useState } from 'react'
import { Bell, RefreshCw, Wrench } from 'lucide-react'

import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { TOOLS_PATH } from '@/lib/tools/links'

import {
  useWorkspaceAlerts,
  type AlertSeverityFilter,
  type AlertStatusFilter,
} from './use-workspace-alerts'
import { WorkspaceAlertCard } from './workspace-alert-card'

const STATUS_OPTIONS: readonly { readonly value: AlertStatusFilter; readonly label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'firing', label: 'Firing' },
  { value: 'resolved', label: 'Resolved' },
]

const SEVERITY_OPTIONS: readonly { readonly value: AlertSeverityFilter; readonly label: string }[] = [
  { value: 'all', label: 'All severities' },
  { value: 'critical', label: 'Critical' },
  { value: 'warning', label: 'Warning' },
  { value: 'info', label: 'Info' },
]

function FilterBar({
  statusFilter,
  severityFilter,
  onStatusChange,
  onSeverityChange,
}: {
  readonly statusFilter: AlertStatusFilter
  readonly severityFilter: AlertSeverityFilter
  readonly onStatusChange: (next: AlertStatusFilter) => void
  readonly onSeverityChange: (next: AlertSeverityFilter) => void
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="inline-flex items-center rounded-lg border border-border bg-card p-0.5" role="group" aria-label="Alert status filter">
        {STATUS_OPTIONS.map((opt) => (
          <button
            key={opt.value}
            type="button"
            aria-pressed={statusFilter === opt.value}
            onClick={() => onStatusChange(opt.value)}
            className={`rounded-md px-3 py-1 text-xs font-medium ${statusFilter === opt.value ? 'bg-primary text-primary-foreground' : 'text-muted-foreground hover:text-foreground'}`}
          >
            {opt.label}
          </button>
        ))}
      </div>
      <label className="flex items-center gap-2 text-xs">
        <span className="text-muted-foreground">Severity</span>
        <select
          aria-label="Severity filter"
          value={severityFilter}
          onChange={(e) => onSeverityChange(e.target.value as AlertSeverityFilter)}
          className="rounded-md border border-border bg-background px-2.5 py-1 text-xs"
        >
          {SEVERITY_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>{opt.label}</option>
          ))}
        </select>
      </label>
    </div>
  )
}

export function WorkspaceAlertsPanel() {
  const manager = useIsWorkspaceManager()
  const [statusFilter, setStatusFilter] = useState<AlertStatusFilter>('all')
  const [severityFilter, setSeverityFilter] = useState<AlertSeverityFilter>('all')
  const query = useWorkspaceAlerts(statusFilter, severityFilter, manager)

  if (!manager) {
    return (
      <div className="mx-auto max-w-4xl p-6" data-testid="workspace-alerts-forbidden">
        <p role="alert" className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground">
          Workspace threshold alerts are visible to workspace owners and admins only.
        </p>
      </div>
    )
  }

  const alerts = query.data?.alerts ?? []
  const firingCount = alerts.filter((a) => a.status === 'firing').length

  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-5 p-6" data-testid="workspace-alerts-page">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 font-serif text-2xl font-medium tracking-[-0.01em]">
            <Bell className="h-5 w-5 text-primary" aria-hidden />
            Dashboard Alerts
          </h1>
          <p className="mt-1 text-xs text-muted-foreground">
            Workspace-scoped threshold and infrastructure alerts ({firingCount} firing in current view).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Link
            href={`${TOOLS_PATH}#telemetry-datasources`}
            className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted"
          >
            <Wrench className="h-3.5 w-3.5" aria-hidden />
            Manage Datasources
          </Link>
          <button
            type="button"
            disabled={query.isFetching}
            onClick={() => void query.refetch()}
            className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted disabled:opacity-50"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden />
            {query.isFetching ? 'Refreshing…' : 'Refresh'}
          </button>
        </div>
      </div>

      <FilterBar
        statusFilter={statusFilter}
        severityFilter={severityFilter}
        onStatusChange={setStatusFilter}
        onSeverityChange={setSeverityFilter}
      />

      {query.isLoading ? (
        <p className="text-xs text-muted-foreground">Loading workspace alerts…</p>
      ) : query.isError ? (
        <p role="alert" className="rounded-lg border border-destructive/40 bg-destructive/5 p-3 text-xs text-destructive">
          Could not load workspace alerts. Try refreshing.
        </p>
      ) : alerts.length === 0 ? (
        <div className="rounded-xl border border-dashed border-border p-8 text-center text-xs text-muted-foreground">
          No workspace alerts match the current filter.
        </div>
      ) : (
        <ul className="m-0 flex list-none flex-col gap-3 p-0">
          {alerts.map((alert) => (
            <WorkspaceAlertCard key={alert.id} alert={alert} />
          ))}
        </ul>
      )}
    </div>
  )
}
