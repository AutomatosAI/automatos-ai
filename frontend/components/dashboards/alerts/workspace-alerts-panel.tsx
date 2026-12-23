'use client'

/**
 * PRD-309 Wave 3 — Dedicated `/dashboards/alerts` workspace alerts history panel.
 * Visible to `workspace:manage` users, filtering `all` | `firing` | `resolved` and severity.
 *
 * Since the dashboards review (package 5, FE-18) the list asks the server again every 30 seconds, loads past its
 * first 100 rows with "Load more", and the lede's firing count is the server's, not a count of the loaded rows.
 */
import Link from 'next/link'
import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { RefreshCw, ShieldCheck, Wrench } from 'lucide-react'

import { PageHeader } from '@/components/shared/page-header'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { dashboardKeys, useDashboardsScope } from '@/hooks/use-dashboards'
import { listTelemetryDatasources, type TelemetryDatasource } from '@/lib/api/datasources'
import { TOOLS_PATH } from '@/lib/tools/links'

import {
  useWorkspaceAlerts,
  type AlertSeverityFilter,
  type AlertStatusFilter,
  type WorkspaceAlertsView,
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

function LoadMore({ alerts }: { readonly alerts: WorkspaceAlertsView }) {
  if (alerts.refreshFailed) {
    return (
      <p role="alert" className="text-xs text-destructive">
        Could not refresh the alerts; these are the last ones loaded.{' '}
        <button type="button" onClick={alerts.refetch} className="font-medium underline underline-offset-2">
          Try again
        </button>
      </p>
    )
  }
  if (alerts.moreFailed) {
    return (
      <p role="alert" className="text-xs text-destructive">
        Could not load more alerts.{' '}
        <button type="button" onClick={alerts.loadMore} className="font-medium underline underline-offset-2">
          Try again
        </button>
      </p>
    )
  }
  if (!alerts.hasMore) return null
  return (
    <button
      type="button"
      disabled={alerts.loadingMore}
      onClick={alerts.loadMore}
      className="self-center rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted disabled:opacity-50"
    >
      {alerts.loadingMore ? 'Loading…' : 'Load more'}
    </button>
  )
}

function DatasourceScopeStrip({ datasources }: { readonly datasources: readonly TelemetryDatasource[] }) {
  if (datasources.length === 0) return null
  return (
    <div
      data-testid="alerts-datasource-scope"
      className="flex flex-wrap items-center gap-2 rounded-lg border border-border bg-card px-3.5 py-2.5 text-xs"
    >
      <span className="inline-flex items-center gap-1.5 font-medium text-foreground">
        <ShieldCheck className="h-3.5 w-3.5 text-success" aria-hidden />
        Telemetry scope
      </span>
      {datasources.map((ds) => (
        <span
          key={ds.id}
          className="inline-flex flex-wrap items-center gap-1.5 rounded-md border border-border bg-background px-2 py-0.5 text-[11px] text-muted-foreground"
        >
          <span className="font-medium text-foreground">{ds.name}</span>
          <span className="font-mono uppercase">{ds.engine}</span>
          <span>·</span>
          <span>{ds.allow_agent_read ? 'Agent Q&A on' : 'Dashboards & alerts only (D7)'}</span>
          {ds.tenant_values.length > 0 && (
            <>
              <span>·</span>
              <span className="font-mono">{ds.tenant_label}: {ds.tenant_values.join(', ')}</span>
            </>
          )}
        </span>
      ))}
    </div>
  )
}

export function WorkspaceAlertsPanel() {
  const manager = useIsWorkspaceManager()
  const { ws, on } = useDashboardsScope()
  const queryClient = useQueryClient()
  const [statusFilter, setStatusFilter] = useState<AlertStatusFilter>('all')
  const [severityFilter, setSeverityFilter] = useState<AlertSeverityFilter>('all')
  const query = useWorkspaceAlerts(statusFilter, severityFilter, manager)
  const datasourcesQuery = useQuery({
    queryKey: [...dashboardKeys.all(ws), 'alerts-datasources'],
    queryFn: listTelemetryDatasources,
    enabled: manager && !!ws && on,
    staleTime: 60_000,
    retry: false,
  })

  if (!manager) {
    return (
      <div className="mx-auto flex w-full max-w-4xl flex-col gap-4 p-6" data-testid="workspace-alerts-forbidden">
        <PageHeader title="Dashboard" titleAccent="Alerts" eyebrow="Dashboards" lede="Workspace threshold and infrastructure alerts." />
        <p role="alert" className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground">
          Workspace threshold alerts are visible to workspace owners and admins only.
        </p>
      </div>
    )
  }

  const alerts = query.alerts
  const handleRefresh = () => {
    query.refetch()
    void datasourcesQuery.refetch()
    void queryClient.invalidateQueries({ queryKey: [...dashboardKeys.all(ws), 'alerts-firing-count'] })
  }

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-5 p-6 pb-24" data-own-room="" data-testid="workspace-alerts-page">
      <PageHeader
        title="Dashboard"
        titleAccent="Alerts"
        eyebrow="Dashboards"
        lede={`Workspace-scoped threshold and infrastructure alerts (${query.firing} firing).`}
        actions={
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
              onClick={handleRefresh}
              className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted disabled:opacity-50"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden />
              {query.isFetching ? 'Refreshing…' : 'Refresh'}
            </button>
          </div>
        }
      />

      <DatasourceScopeStrip datasources={datasourcesQuery.data ?? []} />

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
        <div className="flex flex-col items-center gap-2 rounded-xl border border-dashed border-border p-8 text-center text-xs text-muted-foreground">
          <p className="m-0">No workspace alerts match the current filter.</p>
          <p className="m-0">
            Configure threshold alert rules on live telemetry dashboard tiles, or connect Prometheus / Loki in{' '}
            <Link href={`${TOOLS_PATH}#telemetry-datasources`} className="font-medium text-foreground underline underline-offset-2">
              Tools
            </Link>
            {' '}and{' '}
            <Link href="/dashboards" className="font-medium text-foreground underline underline-offset-2">
              Dashboards
            </Link>
            .
          </p>
        </div>
      ) : (
        <>
          <ul className="m-0 flex list-none flex-col gap-3 p-0">
            {alerts.map((alert) => (
              <WorkspaceAlertCard key={alert.id} alert={alert} />
            ))}
          </ul>
          <LoadMore alerts={query} />
        </>
      )}
    </div>
  )
}
