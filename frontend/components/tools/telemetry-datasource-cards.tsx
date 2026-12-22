'use client'

/**
 * PRD-309 Wave 2 — Presentational cards & row items for Telemetry Datasources on `/tools`.
 */
import Link from 'next/link'
import { CheckCircle2, Pencil, ShieldCheck, Trash2, XCircle } from 'lucide-react'

import type {
  ClusterProxyDefaults,
  TelemetryDatasource,
  TelemetryDatasourceTestResult,
} from '@/lib/api/datasources'
import { sourceKindBadge } from './telemetry-datasource-form'
import type { DeleteConflictState } from './use-telemetry-datasources'

export function ClusterQuickConnectCard({
  defaults,
  busy,
  onConnect,
}: {
  readonly defaults: ClusterProxyDefaults
  readonly busy: boolean
  readonly onConnect: () => void
}) {
  return (
    <div
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-primary/30 bg-primary/5 p-3.5"
      data-testid="cluster-prometheus-quick-connect"
    >
      <div className="space-y-0.5 text-xs">
        <p className="m-0 flex items-center gap-1.5 font-semibold text-foreground">
          <ShieldCheck className="h-4 w-4 text-primary" />
          Cluster Prometheus available
        </p>
        <p className="m-0 text-muted-foreground">
          Connect in one click via the cluster telemetry proxy ({defaults.tenant_label}:{' '}
          {defaults.allowed_tenant_values.join(', ')}) — zero manual tokens required.
        </p>
      </div>
      <button
        type="button"
        disabled={busy}
        onClick={onConnect}
        className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50"
      >
        Connect Cluster Prometheus
      </button>
    </div>
  )
}

export function ConfirmDeleteBanner({
  datasource,
  busy,
  onCancel,
  onConfirm,
}: {
  readonly datasource: TelemetryDatasource
  readonly busy: boolean
  readonly onCancel: () => void
  readonly onConfirm: () => void
}) {
  return (
    <div
      role="alertdialog"
      aria-label={`Confirm delete ${datasource.name}`}
      data-testid="datasource-delete-confirm"
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-destructive/40 bg-destructive/5 p-3.5 text-xs"
    >
      <p className="m-0 text-foreground">
        Delete telemetry datasource <strong>&ldquo;{datasource.name}&rdquo;</strong>? Dashboards referencing it will be checked before removal.
      </p>
      <div className="flex items-center gap-2">
        <button type="button" onClick={onCancel} className="rounded border border-border px-2.5 py-1 text-xs">
          Cancel
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={onConfirm}
          className="rounded bg-destructive px-2.5 py-1 text-xs font-medium text-destructive-foreground disabled:opacity-50"
        >
          Confirm delete
        </button>
      </div>
    </div>
  )
}

export function DeleteConflictBanner({
  conflict,
  busy,
  onCancel,
  onConfirm,
}: {
  readonly conflict: DeleteConflictState
  readonly busy: boolean
  readonly onCancel: () => void
  readonly onConfirm: () => void
}) {
  return (
    <div
      role="alert"
      data-testid="datasource-delete-conflict"
      className="space-y-2 rounded-lg border border-destructive/40 bg-destructive/5 p-3.5 text-xs"
    >
      <p className="m-0 font-semibold text-foreground">
        &ldquo;{conflict.name}&rdquo; is used by {conflict.dependentDashboards.length} dashboard(s)
      </p>
      <p className="m-0 text-muted-foreground">{conflict.message}</p>
      {conflict.dependentDashboards.length > 0 && (
        <ul className="m-0 list-disc pl-4 text-muted-foreground">
          {conflict.dependentDashboards.map((d) => (
            <li key={d.id}>{d.title}</li>
          ))}
        </ul>
      )}
      <div className="flex items-center gap-2 pt-1">
        <button type="button" onClick={onCancel} className="rounded border border-border px-2.5 py-1 text-xs">
          Cancel
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={onConfirm}
          className="rounded bg-destructive px-2.5 py-1 text-xs font-medium text-destructive-foreground"
        >
          Detach feeds and delete
        </button>
      </div>
    </div>
  )
}

export function TelemetryDatasourceRow({
  ds,
  test,
  busy,
  onTest,
  onEdit,
  onDelete,
}: {
  readonly ds: TelemetryDatasource
  readonly test: TelemetryDatasourceTestResult | undefined
  readonly busy: boolean
  readonly onTest: () => void
  readonly onEdit: () => void
  readonly onDelete: () => void
}) {
  return (
    <li
      data-testid={`telemetry-datasource-${ds.id}`}
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-background p-3.5 text-xs"
    >
      <div className="min-w-0 space-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-foreground">{ds.name}</span>
          <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10.5px] uppercase text-muted-foreground">
            {ds.engine}
          </span>
          {ds.auth_mode === 'cluster_proxy' ? (
            <span className="rounded bg-primary/10 px-1.5 py-0.5 text-[10.5px] font-medium text-primary">
              Cluster Proxy (ESO)
            </span>
          ) : ds.credential_id ? (
            <Link
              href={`/settings/credentials?open=${ds.credential_id}`}
              className="rounded bg-muted px-1.5 py-0.5 text-[10.5px] text-foreground underline-offset-2 hover:underline"
            >
              {ds.credential_name ?? `Credential #${ds.credential_id}`} ({sourceKindBadge(ds.credential_source_kind)})
            </Link>
          ) : (
            <span className="rounded bg-muted px-1.5 py-0.5 text-[10.5px] text-muted-foreground">
              {ds.auth_mode === 'none'
                ? 'Auth: None (Local)'
                : `Auth: ${ds.auth_mode}`}
            </span>
          )}
          <span className="rounded bg-muted px-1.5 py-0.5 text-[10.5px] text-muted-foreground">
            Read-only
          </span>
          {!ds.is_enabled && (
            <span className="rounded bg-secondary px-1.5 py-0.5 text-[10.5px] text-warning-ink">
              Disabled
            </span>
          )}
          {ds.allow_agent_read ? (
            <span className="rounded bg-success/10 px-1.5 py-0.5 text-[10.5px] font-medium text-success">
              Agent Q&amp;A on
            </span>
          ) : (
            <span className="rounded bg-muted px-1.5 py-0.5 text-[10.5px] text-muted-foreground">
              Dashboards &amp; alerts only (D7)
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[11.5px] text-muted-foreground">
          <span className="truncate font-mono">{ds.base_url}</span>
          <span>•</span>
          <span>{ds.tenant_label}: {ds.tenant_values.join(', ')}</span>
          {test && (
            <span className="inline-flex items-center gap-1">
              {test.ok ? <CheckCircle2 className="h-3.5 w-3.5 text-success" /> : <XCircle className="h-3.5 w-3.5 text-destructive" />}
              {test.ok ? `${test.metric_count} metrics (${test.took_ms}ms)` : test.error}
            </span>
          )}
        </div>
      </div>
      <div className="flex items-center gap-1.5">
        <button type="button" disabled={busy} onClick={onTest} className="rounded border border-border px-2.5 py-1 text-xs hover:bg-muted disabled:opacity-50">
          Test Connection
        </button>
        <button type="button" disabled={busy} onClick={onEdit} aria-label={`Edit ${ds.name}`} className="rounded border border-border p-1.5 hover:bg-muted disabled:opacity-50">
          <Pencil className="h-3.5 w-3.5" />
        </button>
        <button type="button" disabled={busy} onClick={onDelete} aria-label={`Delete ${ds.name}`} className="rounded border border-border p-1.5 text-destructive hover:bg-destructive/10 disabled:opacity-50">
          <Trash2 className="h-3.5 w-3.5" />
        </button>
      </div>
    </li>
  )
}
