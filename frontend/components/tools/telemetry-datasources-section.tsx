'use client'

/**
 * PRD-309 Wave 2 — Telemetry Datasources section on `/tools` (`#telemetry-datasources`):
 * manages workspace Prometheus & Loki connections bound to Credential Store entries
 * (Local Encrypted, AWS Secrets Manager, Azure Key Vault) or 1-click Enterprise Cluster Proxy.
 */
import { useState } from 'react'
import { Activity, Plus } from 'lucide-react'

import { TelemetryDatasourceForm } from './telemetry-datasource-form'
import {
  ClusterQuickConnectCard,
  ConfirmDeleteBanner,
  DeleteConflictBanner,
  TelemetryDatasourceRow,
} from './telemetry-datasource-cards'
import { useTelemetryDatasources } from './use-telemetry-datasources'

export function TelemetryDatasourcesSection() {
  const s = useTelemetryDatasources()
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null)
  if (s.available !== true) return null
  const hasClusterDatasource = s.datasources.some((d) => d.auth_mode === 'cluster_proxy')
  const pendingDelete = pendingDeleteId ? s.datasources.find((d) => d.id === pendingDeleteId) ?? null : null

  return (
    <section
      id="telemetry-datasources"
      aria-label="Telemetry Datasources"
      data-testid="telemetry-datasources-section"
      className="space-y-4 rounded-xl border border-border bg-card p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Activity className="h-4 w-4 text-primary" />
            Telemetry Datasources
          </h2>
          <p className="text-xs text-muted-foreground">
            Read-only Prometheus and Loki connections for Live Dashboards &amp; Threshold Alerts, backed by your Credential Store or Cloud Vault.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            setPendingDeleteId(null)
            if (s.showForm) { s.setShowForm(false) } else { s.openForm(null) }
          }}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90"
        >
          <Plus className="h-3.5 w-3.5" />
          {s.showForm ? 'Close' : 'Add Datasource'}
        </button>
      </div>

      {s.clusterDefaults?.available && !hasClusterDatasource && (
        <ClusterQuickConnectCard
          defaults={s.clusterDefaults}
          busy={s.busy}
          onConnect={() => void s.handleOneClickClusterConnect()}
        />
      )}

      {s.statusMsg && (
        <div role="status" className="rounded-md bg-muted px-3 py-2 text-xs text-foreground">
          {s.statusMsg}
        </div>
      )}

      {pendingDelete && !s.deleteConflict && (
        <ConfirmDeleteBanner
          datasource={pendingDelete}
          busy={s.busy}
          onCancel={() => setPendingDeleteId(null)}
          onConfirm={() => {
            const target = pendingDelete
            setPendingDeleteId(null)
            void s.handleDelete(target)
          }}
        />
      )}

      {s.deleteConflict && (
        <DeleteConflictBanner
          conflict={s.deleteConflict}
          busy={s.busy}
          onCancel={() => s.setDeleteConflict(null)}
          onConfirm={() => {
            const target = s.datasources.find((d) => d.id === s.deleteConflict?.datasourceId)
            if (target) void s.handleDelete(target, true)
          }}
        />
      )}

      {s.showForm && (
        <TelemetryDatasourceForm
          key={s.editing?.id ?? 'new'}
          editing={s.editing}
          values={s.form}
          credentials={s.credentials}
          clusterDefaults={s.clusterDefaults}
          busy={s.busy}
          onChange={(patch) => s.setForm((prev) => ({ ...prev, ...patch }))}
          onCredentialCreated={(cred) => s.setCredentials((prev) => [cred, ...prev])}
          onSubmit={() => void s.handleSave()}
          onCancel={() => { s.setShowForm(false); s.setEditing(null) }}
        />
      )}

      {s.datasources.length === 0 ? (
        <p className="m-0 text-xs text-muted-foreground">
          No telemetry datasources connected yet. Add Prometheus or Loki to build live dashboards and threshold alerts.
        </p>
      ) : (
        <ul className="m-0 list-none space-y-2 p-0">
          {s.datasources.map((ds) => (
            <TelemetryDatasourceRow
              key={ds.id}
              ds={ds}
              test={s.testResults[ds.id]}
              busy={s.busy}
              onTest={() => void s.handleTest(ds)}
              onEdit={() => { setPendingDeleteId(null); s.openForm(ds) }}
              onDelete={() => { s.setDeleteConflict(null); setPendingDeleteId(ds.id) }}
            />
          ))}
        </ul>
      )}
    </section>
  )
}
