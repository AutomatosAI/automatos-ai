'use client'

/**
 * PRD-309 Wave 2 — Telemetry Datasources section on `/tools` (`#telemetry-datasources`):
 * manages workspace Prometheus & Loki connections bound to Credential Store entries
 * (Local Encrypted, AWS Secrets Manager, Azure Key Vault) or 1-click Enterprise Cluster Proxy.
 */
import Link from 'next/link'
import { useCallback, useEffect, useState } from 'react'
import { Activity, CheckCircle2, Pencil, Plus, ShieldCheck, Trash2, XCircle } from 'lucide-react'

import type { ApiHttpError } from '@/lib/api-client'
import { listCredentials, type Credential } from '@/lib/api/credentials'
import {
  createTelemetryDatasource,
  deleteTelemetryDatasource,
  getClusterProxyDefaults,
  listTelemetryDatasources,
  testTelemetryDatasource,
  updateTelemetryDatasource,
  type ClusterProxyDefaults,
  type TelemetryDatasource,
  type TelemetryDatasourceTestResult,
} from '@/lib/api/datasources'
import {
  initialFormValues,
  sourceKindBadge,
  TelemetryDatasourceForm,
  type DatasourceFormValues,
} from './telemetry-datasource-form'

interface DeleteConflictState {
  readonly datasourceId: string
  readonly name: string
  readonly message: string
  readonly dependentDashboards: readonly { id: string; title: string }[]
}

function parseDeleteConflict(err: unknown, ds: TelemetryDatasource): DeleteConflictState | null {
  if (!(err instanceof Error)) return null
  const { status, body } = err as ApiHttpError
  if (status !== 409 || !body || typeof body !== 'object') return null
  const detail = (body as Record<string, unknown>).detail
  if (!detail || typeof detail !== 'object') return null
  const rec = detail as Record<string, unknown>
  const message = typeof rec.message === 'string' ? rec.message : 'Datasource is referenced by active dashboards.'
  const deps = Array.isArray(rec.dependent_dashboards)
    ? (rec.dependent_dashboards as { id: string; title: string }[])
    : []
  return { datasourceId: ds.id, name: ds.name, message, dependentDashboards: deps }
}

export function TelemetryDatasourcesSection() {
  const [available, setAvailable] = useState<boolean | null>(null)
  const [datasources, setDatasources] = useState<TelemetryDatasource[]>([])
  const [clusterDefaults, setClusterDefaults] = useState<ClusterProxyDefaults | null>(null)
  const [credentials, setCredentials] = useState<Credential[]>([])
  const [showForm, setShowForm] = useState(false)
  const [editing, setEditing] = useState<TelemetryDatasource | null>(null)
  const [form, setForm] = useState<DatasourceFormValues>(() => initialFormValues(null, null))
  const [busy, setBusy] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [testResults, setTestResults] = useState<Record<string, TelemetryDatasourceTestResult>>({})
  const [deleteConflict, setDeleteConflict] = useState<DeleteConflictState | null>(null)

  const refresh = useCallback(async () => {
    try {
      const list = await listTelemetryDatasources()
      setDatasources(list)
      setAvailable(true)
    } catch {
      setAvailable(false)
      return
    }
    const [defaultsRes, credsRes] = await Promise.allSettled([
      getClusterProxyDefaults(),
      listCredentials({ active_only: true }),
    ])
    if (defaultsRes.status === 'fulfilled') setClusterDefaults(defaultsRes.value)
    if (credsRes.status === 'fulfilled') {
      const raw = credsRes.value
      setCredentials(Array.isArray(raw) ? raw : raw?.items ?? [])
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  if (available !== true) return null

  const hasClusterDatasource = datasources.some((d) => d.auth_mode === 'cluster_proxy')

  const openAdd = () => {
    setEditing(null)
    setForm(initialFormValues(null, clusterDefaults))
    setShowForm(true)
    setStatusMsg(null)
  }

  const openEdit = (ds: TelemetryDatasource) => {
    setEditing(ds)
    setForm(initialFormValues(ds, clusterDefaults))
    setShowForm(true)
    setStatusMsg(null)
  }

  const handleOneClickClusterConnect = async () => {
    if (!clusterDefaults?.available || !clusterDefaults.base_url || !clusterDefaults.tenant_label) return
    setBusy(true)
    setStatusMsg(null)
    try {
      await createTelemetryDatasource({
        name: 'Cluster Prometheus',
        engine: clusterDefaults.engine,
        base_url: clusterDefaults.base_url,
        auth_mode: 'cluster_proxy',
        tenant_label: clusterDefaults.tenant_label,
        tenant_values: clusterDefaults.allowed_tenant_values,
        is_enabled: true,
      })
      setStatusMsg('Connected Cluster Prometheus via the platform telemetry proxy.')
      await refresh()
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to connect Cluster Prometheus.')
    } finally {
      setBusy(false)
    }
  }

  const handleSave = async () => {
    const tenantValues = form.tenantValuesInput
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
    if (!form.name.trim() || !form.baseUrl.trim() || !form.tenantLabel.trim() || tenantValues.length === 0) {
      setStatusMsg('Provide Name, Base URL, Tenant Label, and at least one Allowed Value.')
      return
    }
    const minInterval = form.minIntervalInput.trim() ? Number(form.minIntervalInput.trim()) : null
    setBusy(true)
    setStatusMsg(null)
    try {
      if (editing) {
        await updateTelemetryDatasource(editing.id, {
          name: form.name.trim(),
          base_url: form.baseUrl.trim(),
          auth_mode: form.authMode,
          ...(form.authMode !== 'none' && form.authMode !== 'cluster_proxy'
            ? { credential_id: form.credentialId }
            : {}),
          tenant_label: form.tenantLabel.trim(),
          tenant_values: tenantValues,
          min_interval_seconds: minInterval,
          is_enabled: form.isEnabled,
        })
        setStatusMsg(`Updated datasource "${form.name.trim()}".`)
      } else {
        await createTelemetryDatasource({
          name: form.name.trim(),
          engine: form.engine,
          base_url: form.baseUrl.trim(),
          auth_mode: form.authMode,
          ...(form.authMode !== 'none' && form.authMode !== 'cluster_proxy'
            ? { credential_id: form.credentialId }
            : {}),
          tenant_label: form.tenantLabel.trim(),
          tenant_values: tenantValues,
          min_interval_seconds: minInterval,
          is_enabled: form.isEnabled,
        })
        setStatusMsg(`Connected datasource "${form.name.trim()}".`)
      }
      setShowForm(false)
      setEditing(null)
      await refresh()
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to save telemetry datasource.')
    } finally {
      setBusy(false)
    }
  }

  const handleTest = async (ds: TelemetryDatasource) => {
    setBusy(true)
    setStatusMsg(null)
    try {
      const res = await testTelemetryDatasource(ds.id)
      setTestResults((prev) => ({ ...prev, [ds.id]: res }))
      setStatusMsg(
        res.ok
          ? `"${ds.name}" reachable (${res.metric_count} metrics, ${res.label_count} labels, ${res.took_ms}ms).`
          : `"${ds.name}" test failed: ${res.error || 'Unreachable'}`,
      )
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : `Failed to test "${ds.name}".`)
    } finally {
      setBusy(false)
    }
  }

  const handleDelete = async (ds: TelemetryDatasource, force = false) => {
    setBusy(true)
    setStatusMsg(null)
    try {
      await deleteTelemetryDatasource(ds.id, force ? { force: true } : undefined)
      setDeleteConflict(null)
      setStatusMsg(`Removed datasource "${ds.name}".`)
      await refresh()
    } catch (err) {
      const conflict = parseDeleteConflict(err, ds)
      if (conflict) {
        setDeleteConflict(conflict)
      } else {
        setStatusMsg(err instanceof Error ? err.message : `Failed to delete "${ds.name}".`)
      }
    } finally {
      setBusy(false)
    }
  }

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
          onClick={() => (showForm ? setShowForm(false) : openAdd())}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90"
        >
          <Plus className="h-3.5 w-3.5" />
          {showForm ? 'Close' : 'Add Datasource'}
        </button>
      </div>

      {clusterDefaults?.available && !hasClusterDatasource && (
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
              Connect in one click via the cluster telemetry proxy ({clusterDefaults.tenant_label}:{' '}
              {clusterDefaults.allowed_tenant_values.join(', ')}) — zero manual tokens required.
            </p>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleOneClickClusterConnect()}
            className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50"
          >
            Connect Cluster Prometheus
          </button>
        </div>
      )}

      {statusMsg && (
        <div role="status" className="rounded-md bg-muted px-3 py-2 text-xs text-foreground">
          {statusMsg}
        </div>
      )}

      {deleteConflict && (
        <div
          role="alert"
          data-testid="datasource-delete-conflict"
          className="space-y-2 rounded-lg border border-destructive/40 bg-destructive/5 p-3.5 text-xs"
        >
          <p className="m-0 font-semibold text-foreground">
            &ldquo;{deleteConflict.name}&rdquo; is used by {deleteConflict.dependentDashboards.length} dashboard(s)
          </p>
          <p className="m-0 text-muted-foreground">{deleteConflict.message}</p>
          {deleteConflict.dependentDashboards.length > 0 && (
            <ul className="m-0 list-disc pl-4 text-muted-foreground">
              {deleteConflict.dependentDashboards.map((d) => (
                <li key={d.id}>{d.title}</li>
              ))}
            </ul>
          )}
          <div className="flex items-center gap-2 pt-1">
            <button
              type="button"
              onClick={() => setDeleteConflict(null)}
              className="rounded border border-border px-2.5 py-1 text-xs"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                const target = datasources.find((d) => d.id === deleteConflict.datasourceId)
                if (target) void handleDelete(target, true)
              }}
              className="rounded bg-destructive px-2.5 py-1 text-xs font-medium text-destructive-foreground"
            >
              Detach feeds and delete
            </button>
          </div>
        </div>
      )}

      {showForm && (
        <TelemetryDatasourceForm
          editing={editing}
          values={form}
          credentials={credentials}
          clusterDefaults={clusterDefaults}
          busy={busy}
          onChange={(patch) => setForm((prev) => ({ ...prev, ...patch }))}
          onCredentialCreated={(cred) => setCredentials((prev) => [cred, ...prev])}
          onSubmit={() => void handleSave()}
          onCancel={() => {
            setShowForm(false)
            setEditing(null)
          }}
        />
      )}

      {datasources.length === 0 ? (
        <p className="m-0 text-xs text-muted-foreground">
          No telemetry datasources connected yet. Add Prometheus or Loki to build live dashboards and threshold alerts.
        </p>
      ) : (
        <ul className="m-0 list-none space-y-2 p-0">
          {datasources.map((ds) => {
            const test = testResults[ds.id]
            return (
              <li
                key={ds.id}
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
                        {ds.auth_mode}
                      </span>
                    )}
                    {!ds.is_enabled && (
                      <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10.5px] text-amber-700 dark:text-amber-300">
                        Disabled
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-[11.5px] text-muted-foreground">
                    <span className="truncate font-mono">{ds.base_url}</span>
                    <span>•</span>
                    <span>
                      {ds.tenant_label}: {ds.tenant_values.join(', ')}
                    </span>
                    {test && (
                      <span className="inline-flex items-center gap-1">
                        {test.ok ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                        ) : (
                          <XCircle className="h-3.5 w-3.5 text-destructive" />
                        )}
                        {test.ok ? `${test.metric_count} metrics (${test.took_ms}ms)` : test.error}
                      </span>
                    )}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleTest(ds)}
                    className="rounded border border-border px-2.5 py-1 text-xs hover:bg-muted disabled:opacity-50"
                  >
                    Test Connection
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => openEdit(ds)}
                    aria-label={`Edit ${ds.name}`}
                    className="rounded border border-border p-1.5 hover:bg-muted disabled:opacity-50"
                  >
                    <Pencil className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleDelete(ds)}
                    aria-label={`Delete ${ds.name}`}
                    className="rounded border border-border p-1.5 text-destructive hover:bg-destructive/10 disabled:opacity-50"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
