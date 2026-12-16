'use client'

/**
 * PRD-309 Wave 2 — Add / Edit form for Telemetry Datasources on `/tools`, with a
 * Credential Store picker and inline "Create credential…" flow.
 */
import { useState } from 'react'

import type { Credential, CredentialSourceKind } from '@/lib/api/credentials'
import type {
  ClusterProxyDefaults,
  TelemetryAuthMode,
  TelemetryDatasource,
  TelemetryEngine,
} from '@/lib/api/datasources'
import { InlineCreateCredential } from './inline-create-credential'

export interface DatasourceFormValues {
  readonly name: string
  readonly engine: TelemetryEngine
  readonly baseUrl: string
  readonly authMode: TelemetryAuthMode
  readonly credentialId: number | null
  readonly tenantLabel: string
  readonly tenantValuesInput: string
  readonly minIntervalInput: string
  readonly isEnabled: boolean
  /** PRD-311 D7: null on create = let backend apply edition default (true locally, false on Enterprise). */
  readonly allowAgentRead: boolean | null
}

export function initialFormValues(
  editing: TelemetryDatasource | null,
  clusterDefaults: ClusterProxyDefaults | null,
): DatasourceFormValues {
  if (editing) {
    return {
      name: editing.name,
      engine: editing.engine,
      baseUrl: editing.base_url,
      authMode: editing.auth_mode,
      credentialId: editing.credential_id,
      tenantLabel: editing.tenant_label,
      tenantValuesInput: editing.tenant_values.join(', '),
      minIntervalInput: editing.min_interval_seconds !== null ? String(editing.min_interval_seconds) : '',
      isEnabled: editing.is_enabled,
      allowAgentRead: editing.allow_agent_read,
    }
  }
  return {
    name: '',
    engine: 'prometheus',
    baseUrl: '',
    authMode: 'bearer',
    credentialId: null,
    tenantLabel: clusterDefaults?.tenant_label || 'namespace',
    tenantValuesInput: '',
    minIntervalInput: '',
    isEnabled: true,
    allowAgentRead: null,
  }
}

export function sourceKindBadge(kind: CredentialSourceKind | null | undefined): string {
  if (kind === 'aws_secrets_manager') return 'AWS Vault'
  if (kind === 'azure_key_vault') return 'Azure Vault'
  return 'Encrypted'
}

const PREFERRED_TYPES_BY_AUTH_MODE: Readonly<Partial<Record<TelemetryAuthMode, readonly string[]>>> = {
  bearer: ['telemetry_bearer_token', 'httpBearerAuth'],
  proxy_token: ['telemetry_bearer_token', 'httpBearerAuth'],
  basic: ['telemetry_basic_auth', 'httpBasicAuth'],
  header: ['telemetry_custom_header'],
}

function credentialOptionLabel(c: Credential): string {
  const typeTag = c.credential_type_display_name || c.credential_type_name
  return typeTag ? `${c.name} — ${typeTag} (${sourceKindBadge(c.source_kind)})` : `${c.name} (${sourceKindBadge(c.source_kind)})`
}

function CredentialPickerBlock({
  authMode,
  credentialId,
  credentials,
  creatingCred,
  onToggleCreate,
  onSelectCredential,
  onCredentialCreated,
}: {
  readonly authMode: TelemetryAuthMode
  readonly credentialId: number | null
  readonly credentials: readonly Credential[]
  readonly creatingCred: boolean
  readonly onToggleCreate: () => void
  readonly onSelectCredential: (id: number | null) => void
  readonly onCredentialCreated: (cred: Credential) => void
}) {
  const preferred = new Set(PREFERRED_TYPES_BY_AUTH_MODE[authMode] ?? [])
  const recommended = credentials.filter((c) => preferred.has(c.credential_type_name))
  const other = credentials.filter((c) => !preferred.has(c.credential_type_name))

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-end gap-2">
        <label className="min-w-[220px] flex-1 space-y-1 text-xs">
          <span className="font-medium">Credential (from Credential Store)</span>
          <select
            aria-label="Credential"
            value={credentialId ?? ''}
            onChange={(e) => onSelectCredential(e.target.value ? Number(e.target.value) : null)}
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          >
            <option value="">Select a credential…</option>
            {recommended.length > 0 && other.length > 0 ? (
              <>
                <optgroup label="Recommended telemetry credentials">
                  {recommended.map((c) => (
                    <option key={c.id} value={c.id}>{credentialOptionLabel(c)}</option>
                  ))}
                </optgroup>
                <optgroup label="Other credentials">
                  {other.map((c) => (
                    <option key={c.id} value={c.id}>{credentialOptionLabel(c)}</option>
                  ))}
                </optgroup>
              </>
            ) : (
              credentials.map((c) => (
                <option key={c.id} value={c.id}>{credentialOptionLabel(c)}</option>
              ))
            )}
          </select>
        </label>
        <button
          type="button"
          onClick={onToggleCreate}
          className="rounded-md border border-border px-2.5 py-1.5 text-xs font-medium text-foreground hover:bg-muted"
        >
          {creatingCred ? 'Hide credential form' : '+ Create credential…'}
        </button>
      </div>
      {creatingCred && (
        <InlineCreateCredential
          authMode={authMode}
          onCreated={onCredentialCreated}
          onCancel={onToggleCreate}
        />
      )}
    </div>
  )
}

export function TelemetryDatasourceForm({
  editing,
  values,
  credentials,
  clusterDefaults,
  busy,
  onChange,
  onCredentialCreated,
  onSubmit,
  onCancel,
}: {
  readonly editing: TelemetryDatasource | null
  readonly values: DatasourceFormValues
  readonly credentials: readonly Credential[]
  readonly clusterDefaults: ClusterProxyDefaults | null
  readonly busy: boolean
  readonly onChange: (patch: Partial<DatasourceFormValues>) => void
  readonly onCredentialCreated: (cred: Credential) => void
  readonly onSubmit: () => void
  readonly onCancel: () => void
}) {
  const [creatingCred, setCreatingCred] = useState(false)
  const isClusterProxy = values.authMode === 'cluster_proxy'
  const needsCredential = values.authMode !== 'none' && !isClusterProxy

  const handleAuthModeChange = (next: TelemetryAuthMode) => {
    if (next === 'cluster_proxy' && clusterDefaults?.available) {
      onChange({
        authMode: next,
        engine: clusterDefaults.engine,
        baseUrl: clusterDefaults.base_url ?? '',
        tenantLabel: clusterDefaults.tenant_label ?? 'namespace',
        tenantValuesInput: clusterDefaults.allowed_tenant_values.join(', '),
        credentialId: null,
      })
      setCreatingCred(false)
      return
    }
    onChange({ authMode: next, ...(next === 'none' ? { credentialId: null } : {}) })
  }

  return (
    <div className="space-y-3 rounded-lg border border-border bg-background p-4" data-testid="telemetry-datasource-form">
      <div className="grid gap-3 sm:grid-cols-3">
        <label className="space-y-1 text-xs">
          <span className="font-medium">Name</span>
          <input type="text" value={values.name} onChange={(e) => onChange({ name: e.target.value })} placeholder="e.g. Prod Prometheus" className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs" />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Engine</span>
          <select value={values.engine} disabled={editing !== null || isClusterProxy} onChange={(e) => onChange({ engine: e.target.value as TelemetryEngine })} className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs disabled:opacity-60">
            <option value="prometheus">Prometheus / AMP</option>
            <option value="loki">Loki (Logs)</option>
          </select>
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Authentication</span>
          <select value={values.authMode} onChange={(e) => handleAuthModeChange(e.target.value as TelemetryAuthMode)} className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs">
            <option value="none">None (no auth)</option>
            <option value="bearer">Bearer Token (Credential Store)</option>
            <option value="basic">Basic Auth (Credential Store)</option>
            <option value="header">Custom Header (Credential Store)</option>
            <option value="proxy_token">Proxy Token (Credential Store)</option>
            {((clusterDefaults?.available && editing?.engine !== 'loki') || isClusterProxy) && (
              <option value="cluster_proxy">Cluster Proxy (auto-mounted ESO token)</option>
            )}
          </select>
        </label>
      </div>
      <label className="block space-y-1 text-xs">
        <span className="font-medium">Base URL</span>
        <input type="url" value={values.baseUrl} readOnly={isClusterProxy} onChange={(e) => onChange({ baseUrl: e.target.value })} placeholder="https://prometheus.internal.corp" className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs read-only:bg-muted/40" />
      </label>
      {needsCredential && (
        <CredentialPickerBlock
          authMode={values.authMode}
          credentialId={values.credentialId}
          credentials={credentials}
          creatingCred={creatingCred}
          onToggleCreate={() => setCreatingCred((v) => !v)}
          onSelectCredential={(credentialId) => onChange({ credentialId })}
          onCredentialCreated={(cred) => {
            onCredentialCreated(cred)
            onChange({ credentialId: cred.id })
            setCreatingCred(false)
          }}
        />
      )}
      <div className="grid gap-3 sm:grid-cols-3">
        <label className="space-y-1 text-xs">
          <span className="font-medium">Tenant Label</span>
          <input type="text" value={values.tenantLabel} readOnly={isClusterProxy} onChange={(e) => onChange({ tenantLabel: e.target.value })} placeholder="namespace" className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs read-only:bg-muted/40" />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Allowed Values (comma-separated)</span>
          <input type="text" value={values.tenantValuesInput} onChange={(e) => onChange({ tenantValuesInput: e.target.value })} placeholder="automatos, payments" className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs" />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Min Refresh Interval (seconds, optional)</span>
          <input type="number" min={1} value={values.minIntervalInput} onChange={(e) => onChange({ minIntervalInput: e.target.value })} placeholder="Default" className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs" />
        </label>
      </div>
      <div className="space-y-2 pt-1">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-1.5">
            <label className="flex items-center gap-2 text-xs">
              <input type="checkbox" checked={values.isEnabled} onChange={(e) => onChange({ isEnabled: e.target.checked })} />
              <span>Enabled for dashboards &amp; alerts</span>
            </label>
            <label className="flex items-start gap-2 text-xs">
              <input
                type="checkbox"
                checked={values.allowAgentRead === true}
                onChange={(e) => onChange({ allowAgentRead: e.target.checked })}
                className="mt-0.5"
              />
              <span>
                <span className="font-medium">Allow agents to read query values in chat</span>
                <span className="block text-[11px] text-muted-foreground">
                  {editing === null && values.allowAgentRead === null
                    ? 'Leave unchecked to use edition default (off on Enterprise per D7, on locally), or check to explicitly allow conversational Q&A.'
                    : 'When off (Enterprise D7 default), agents can still build dashboards and alerts, while raw metric/log values stay out of chat replies.'}
                </span>
              </span>
            </label>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" onClick={onCancel} className="rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted">Cancel</button>
            <button type="button" disabled={busy} onClick={onSubmit} className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50">
              {busy ? 'Saving…' : editing ? 'Save Datasource' : 'Connect Datasource'}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
