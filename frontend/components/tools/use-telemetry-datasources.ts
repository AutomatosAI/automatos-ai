'use client'

/**
 * PRD-309 Wave 2 — State & API orchestration hook for Telemetry Datasources on `/tools`.
 */
import { useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'

import { useDatasourceRequests } from '@/components/shared/credentials/use-credential-requests'
import type { ApiHttpError } from '@/lib/api-client'
import type { Credential } from '@/lib/api/credentials'
import { listAllCredentials } from '@/lib/api/list-all-credentials'
import {
  getClusterProxyDefaults,
  listTelemetryDatasources,
  testTelemetryDatasource,
  type ClusterProxyDefaults,
  type TelemetryDatasource,
  type TelemetryDatasourceTestResult,
} from '@/lib/api/datasources'
import { isHiddenStatus, LOAD_FAILED_LINE } from './developer-parts'
import { initialFormValues, type DatasourceFormValues } from './telemetry-datasource-form'

/** What a delete is asked about: enough to ask again once the list no longer holds the datasource. */
type DeleteTarget = Pick<TelemetryDatasource, 'id' | 'name'>

export interface DeleteConflictState {
  readonly datasource: DeleteTarget
  readonly dependentDashboards: readonly { id: string; title: string }[]
}

/** The dashboards that read the datasource, when that is why the server refused (409); null for any other failure. */
function parseDeleteConflict(err: unknown, ds: DeleteTarget): DeleteConflictState | null {
  if (!(err instanceof Error)) return null
  const { status, body } = err as ApiHttpError
  if (status !== 409 || !body || typeof body !== 'object') return null
  const detail = (body as Record<string, unknown>).detail
  if (!detail || typeof detail !== 'object') return null
  const rec = detail as Record<string, unknown>
  const deps = Array.isArray(rec.dependent_dashboards)
    ? (rec.dependent_dashboards as { id: string; title: string }[])
    : []
  return { datasource: { id: ds.id, name: ds.name }, dependentDashboards: deps }
}

type DatasourceRequests = ReturnType<typeof useDatasourceRequests>

async function submitDatasourceForm(
  editing: TelemetryDatasource | null,
  form: DatasourceFormValues,
  requests: DatasourceRequests,
): Promise<string> {
  const tenantValues = form.tenantValuesInput.split(',').map((s) => s.trim()).filter(Boolean)
  if (!form.name.trim() || !form.baseUrl.trim() || !form.tenantLabel.trim() || tenantValues.length === 0) {
    throw new Error('Provide Name, Base URL, Tenant Label, and at least one Allowed Value.')
  }
  const minInterval = form.minIntervalInput.trim() ? Number(form.minIntervalInput.trim()) : null
  const credPatch = form.authMode !== 'none' && form.authMode !== 'cluster_proxy' ? { credential_id: form.credentialId } : {}
  const base = {
    name: form.name.trim(),
    base_url: form.baseUrl.trim(),
    auth_mode: form.authMode,
    ...credPatch,
    tenant_label: form.tenantLabel.trim(),
    tenant_values: tenantValues,
    min_interval_seconds: minInterval,
    is_enabled: form.isEnabled,
    allow_agent_read: form.allowAgentRead,
  }
  if (editing) {
    await requests.update(editing.id, base)
    return `Updated datasource "${form.name.trim()}".`
  }
  await requests.create({ ...base, engine: form.engine })
  return `Connected datasource "${form.name.trim()}".`
}

async function connectClusterDefault(defaults: ClusterProxyDefaults, requests: DatasourceRequests): Promise<string> {
  await requests.create({
    name: 'Cluster Prometheus',
    engine: defaults.engine,
    base_url: defaults.base_url ?? '',
    auth_mode: 'cluster_proxy',
    tenant_label: defaults.tenant_label ?? 'namespace',
    tenant_values: defaults.allowed_tenant_values,
    is_enabled: true,
  })
  return 'Connected Cluster Prometheus via the platform telemetry proxy.'
}

async function loadExtras(): Promise<{ defaults: ClusterProxyDefaults | null; creds: Credential[] }> {
  const [defaultsRes, credsRes] = await Promise.allSettled([
    getClusterProxyDefaults(),
    listAllCredentials({ active_only: true }),
  ])
  const defaults = defaultsRes.status === 'fulfilled' ? defaultsRes.value : null
  const creds = credsRes.status === 'fulfilled' ? credsRes.value : []
  return { defaults, creds }
}

function formatTestStatus(name: string, res: TelemetryDatasourceTestResult): string {
  return res.ok
    ? `"${name}" reachable (${res.metric_count} metrics, ${res.label_count} labels, ${res.took_ms}ms).`
    : `"${name}" test failed: ${res.error || 'Unreachable'}`
}

function useDatasourceActions(args: {
  requests: DatasourceRequests
  clusterDefaults: ClusterProxyDefaults | null
  editing: TelemetryDatasource | null
  form: DatasourceFormValues
  refresh: () => Promise<void>
  setBusy: (b: boolean) => void
  setStatusMsg: (m: string | null) => void
  setShowForm: (b: boolean) => void
  setEditing: (ds: TelemetryDatasource | null) => void
  setTestResults: React.Dispatch<React.SetStateAction<Record<string, TelemetryDatasourceTestResult>>>
  setDeleteConflict: (c: DeleteConflictState | null) => void
}) {
  const runBusy = async (fn: () => Promise<void>, fallbackErr: string) => {
    args.setBusy(true); args.setStatusMsg(null)
    try { await fn() }
    catch (err) { args.setStatusMsg(err instanceof Error ? err.message : fallbackErr) }
    finally { args.setBusy(false) }
  }

  const handleOneClickClusterConnect = () => {
    const d = args.clusterDefaults
    if (!d?.available || !d.base_url || !d.tenant_label) return Promise.resolve()
    return runBusy(async () => { args.setStatusMsg(await connectClusterDefault(d, args.requests)); await args.refresh() }, 'Failed to connect Cluster Prometheus.')
  }

  const handleSave = () => runBusy(async () => {
    const msg = await submitDatasourceForm(args.editing, args.form, args.requests)
    args.setShowForm(false); args.setEditing(null); args.setStatusMsg(msg); await args.refresh()
  }, 'Failed to save telemetry datasource.')

  const handleTest = (ds: TelemetryDatasource) => runBusy(async () => {
    const res = await testTelemetryDatasource(ds.id)
    args.setTestResults((prev) => ({ ...prev, [ds.id]: res }))
    args.setStatusMsg(formatTestStatus(ds.name, res))
  }, `Failed to test "${ds.name}".`)

  /** Rejects when it was refused, after saying so in a toast: the question that asked lies over the status line.
   *  Dashboards that read it are no refusal yet: they are the second question. */
  const handleDelete = async (ds: DeleteTarget, force = false) => {
    args.setBusy(true); args.setStatusMsg(null)
    try {
      await args.requests.remove(ds.id, force ? { force: true } : undefined)
      args.setDeleteConflict(null); args.setStatusMsg(`Removed datasource "${ds.name}".`); await args.refresh()
    } catch (err) {
      const conflict = parseDeleteConflict(err, ds)
      if (conflict) { args.setDeleteConflict(conflict); return }
      toast.error(err instanceof Error ? err.message : `Failed to delete "${ds.name}".`)
      throw err
    } finally { args.setBusy(false) }
  }

  return { handleOneClickClusterConnect, handleSave, handleTest, handleDelete }
}

export function useTelemetryDatasources() {
  const requests = useDatasourceRequests()
  const [available, setAvailable] = useState<boolean | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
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
  /** The datasource whose Delete waits for a yes. */
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try { setDatasources(await listTelemetryDatasources()); setLoadError(null); setAvailable(true) }
    catch (err) {
      if (isHiddenStatus(err)) { setLoadError(null); setAvailable(false) }
      else { setLoadError(LOAD_FAILED_LINE); setAvailable(true) }
      return
    }
    const { defaults, creds } = await loadExtras()
    if (defaults) setClusterDefaults(defaults)
    setCredentials(creds)
  }, [])

  useEffect(() => { void refresh() }, [refresh])

  const openForm = (ds: TelemetryDatasource | null) => {
    setPendingDeleteId(null); setEditing(ds); setForm(initialFormValues(ds, clusterDefaults)); setShowForm(true); setStatusMsg(null)
  }

  /** The page's Add: the form opens empty. One already open to add a datasource keeps what was typed. */
  const openAddForm = () => { if (!showForm || editing) openForm(null) }

  const actions = useDatasourceActions({
    requests, clusterDefaults, editing, form, refresh, setBusy, setStatusMsg, setShowForm, setEditing, setTestResults, setDeleteConflict,
  })

  return {
    available, loadError, refresh, datasources, clusterDefaults, credentials, setCredentials,
    showForm, setShowForm, editing, setEditing, form, setForm, busy, statusMsg,
    testResults, deleteConflict, setDeleteConflict, pendingDeleteId, setPendingDeleteId, openForm, openAddForm, ...actions,
  }
}

export type TelemetryDatasourcesState = ReturnType<typeof useTelemetryDatasources>
