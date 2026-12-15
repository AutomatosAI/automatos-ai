'use client'

/**
 * PRD-309 Wave 2 — Add / Edit form for Telemetry Datasources on `/tools`, with a
 * Credential Store picker and inline "Create credential…" flow (Local Encrypted,
 * AWS Secrets Manager, or Azure Key Vault on non-SaaS installs).
 */
import { useState } from 'react'

import { useWorkspace } from '@/hooks/use-workspace'
import { isSaaS } from '@/lib/auth-edition'
import {
  createCredential,
  listCredentialTypes,
  type Credential,
  type CredentialSourceKind,
  type CredentialType,
} from '@/lib/api/credentials'
import type {
  ClusterProxyDefaults,
  TelemetryAuthMode,
  TelemetryDatasource,
  TelemetryEngine,
} from '@/lib/api/datasources'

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
  }
}

export function sourceKindBadge(kind: CredentialSourceKind | null | undefined): string {
  if (kind === 'aws_secrets_manager') return 'AWS Vault'
  if (kind === 'azure_key_vault') return 'Azure Vault'
  return 'Encrypted'
}

const AUTH_TYPE_FOR_MODE: Partial<Record<TelemetryAuthMode, string>> = {
  bearer: 'telemetry_bearer_token',
  proxy_token: 'telemetry_bearer_token',
  basic: 'telemetry_basic_auth',
  header: 'telemetry_custom_header',
}

function InlineCreateCredential({
  authMode,
  onCreated,
  onCancel,
}: {
  readonly authMode: TelemetryAuthMode
  readonly onCreated: (cred: Credential) => void
  readonly onCancel: () => void
}) {
  const { workspaceId } = useWorkspace()
  const [name, setName] = useState('')
  const [sourceKind, setSourceKind] = useState<CredentialSourceKind>('internal_encrypted')
  const [token, setToken] = useState('')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [headerName, setHeaderName] = useState('')
  const [headerValue, setHeaderValue] = useState('')
  const [secretArn, setSecretArn] = useState('')
  const [roleArn, setRoleArn] = useState('')
  const [vaultUrl, setVaultUrl] = useState('')
  const [secretName, setSecretName] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const targetTypeName = AUTH_TYPE_FOR_MODE[authMode] ?? 'telemetry_bearer_token'

  const handleCreate = async () => {
    setError(null)
    if (!name.trim()) {
      setError('Credential name is required.')
      return
    }
    setSaving(true)
    try {
      const types: CredentialType[] = await listCredentialTypes({ active_only: true })
      const credType = types.find((t) => t.name === targetTypeName)
      if (!credType) throw new Error(`Credential type "${targetTypeName}" is unavailable.`)

      if (sourceKind === 'internal_encrypted') {
        const credential_data =
          authMode === 'basic'
            ? { username: username.trim(), password }
            : authMode === 'header'
              ? { header_name: headerName.trim(), header_value: headerValue }
              : { token: token.trim() }
        const created = await createCredential({
          name: name.trim(),
          credential_type_id: credType.id,
          source_kind: 'internal_encrypted',
          credential_data,
        })
        onCreated(created)
      } else {
        const plain_fields: Record<string, string> =
          authMode === 'basic'
            ? { username: username.trim() }
            : authMode === 'header'
              ? { header_name: headerName.trim() }
              : {}
        const external_source_config =
          sourceKind === 'aws_secrets_manager'
            ? { secret_arn: secretArn.trim(), ...(roleArn.trim() ? { role_arn: roleArn.trim() } : {}), plain_fields }
            : { vault_url: vaultUrl.trim(), secret_name: secretName.trim(), plain_fields }
        const created = await createCredential({
          name: name.trim(),
          credential_type_id: credType.id,
          source_kind: sourceKind,
          external_source_config,
        })
        onCreated(created)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create credential.')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div
      className="space-y-2.5 rounded-md border border-border bg-muted/30 p-3 text-xs"
      data-testid="inline-create-credential"
    >
      <div className="flex items-center justify-between">
        <span className="font-semibold text-foreground">Create credential ({targetTypeName})</span>
        <button type="button" onClick={onCancel} className="text-muted-foreground hover:text-foreground">
          Cancel
        </button>
      </div>
      {error && <p role="alert" className="m-0 text-destructive">{error}</p>}
      <div className="grid gap-2 sm:grid-cols-2">
        <label className="space-y-1">
          <span className="font-medium">Credential Name</span>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. Prod Prometheus Token"
            className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
          />
        </label>
        <label className="space-y-1">
          <span className="font-medium">Secret Source</span>
          <select
            value={sourceKind}
            onChange={(e) => setSourceKind(e.target.value as CredentialSourceKind)}
            className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
          >
            <option value="internal_encrypted">Stored in Automatos (encrypted)</option>
            <option value="aws_secrets_manager">AWS Secrets Manager (IAM Role)</option>
            {!isSaaS && <option value="azure_key_vault">Azure Key Vault (Workload Identity)</option>}
          </select>
        </label>
      </div>

      {authMode === 'basic' && (
        <label className="block space-y-1">
          <span className="font-medium">Username</span>
          <input
            type="text"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
          />
        </label>
      )}
      {authMode === 'header' && (
        <label className="block space-y-1">
          <span className="font-medium">Header Name</span>
          <input
            type="text"
            value={headerName}
            onChange={(e) => setHeaderName(e.target.value)}
            placeholder="X-Scope-OrgID"
            className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
          />
        </label>
      )}

      {sourceKind === 'internal_encrypted' ? (
        authMode === 'basic' ? (
          <label className="block space-y-1">
            <span className="font-medium">Password</span>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
            />
          </label>
        ) : authMode === 'header' ? (
          <label className="block space-y-1">
            <span className="font-medium">Header Value</span>
            <input
              type="password"
              value={headerValue}
              onChange={(e) => setHeaderValue(e.target.value)}
              className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
            />
          </label>
        ) : (
          <label className="block space-y-1">
            <span className="font-medium">Bearer Token</span>
            <input
              type="password"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="Secret token (stored encrypted)"
              className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
            />
          </label>
        )
      ) : sourceKind === 'aws_secrets_manager' ? (
        <div className="space-y-2">
          <div className="grid gap-2 sm:grid-cols-2">
            <label className="space-y-1">
              <span className="font-medium">Secret ARN</span>
              <input
                type="text"
                value={secretArn}
                onChange={(e) => setSecretArn(e.target.value)}
                placeholder="arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom"
                className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium">IAM Role ARN</span>
              <input
                type="text"
                value={roleArn}
                onChange={(e) => setRoleArn(e.target.value)}
                placeholder="arn:aws:iam::123456789012:role/my-secrets-reader"
                className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
              />
            </label>
          </div>
          {workspaceId && (
            <p className="m-0 font-mono text-[11px] text-muted-foreground">
              Trust policy ExternalId: <span className="text-foreground">{workspaceId}</span>
            </p>
          )}
        </div>
      ) : (
        <div className="grid gap-2 sm:grid-cols-2">
          <label className="space-y-1">
            <span className="font-medium">Key Vault URL</span>
            <input
              type="url"
              value={vaultUrl}
              onChange={(e) => setVaultUrl(e.target.value)}
              placeholder="https://my-vault.vault.azure.net"
              className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium">Secret Name</span>
            <input
              type="text"
              value={secretName}
              onChange={(e) => setSecretName(e.target.value)}
              placeholder="prom-bearer-token"
              className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
            />
          </label>
        </div>
      )}

      <button
        type="button"
        disabled={saving}
        onClick={() => void handleCreate()}
        className="rounded bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground disabled:opacity-50"
      >
        {saving ? 'Creating…' : 'Save & Select Credential'}
      </button>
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
          <input
            type="text"
            value={values.name}
            onChange={(e) => onChange({ name: e.target.value })}
            placeholder="e.g. Prod Prometheus"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Engine</span>
          <select
            value={values.engine}
            disabled={editing !== null || isClusterProxy}
            onChange={(e) => onChange({ engine: e.target.value as TelemetryEngine })}
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs disabled:opacity-60"
          >
            <option value="prometheus">Prometheus / AMP</option>
            <option value="loki">Loki (Logs)</option>
          </select>
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Authentication</span>
          <select
            value={values.authMode}
            onChange={(e) => handleAuthModeChange(e.target.value as TelemetryAuthMode)}
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          >
            <option value="none">None (no auth)</option>
            <option value="bearer">Bearer Token (Credential Store)</option>
            <option value="basic">Basic Auth (Credential Store)</option>
            <option value="header">Custom Header (Credential Store)</option>
            <option value="proxy_token">Proxy Token (Credential Store)</option>
            {clusterDefaults?.available && (
              <option value="cluster_proxy">Cluster Proxy (auto-mounted ESO token)</option>
            )}
          </select>
        </label>
      </div>

      <label className="block space-y-1 text-xs">
        <span className="font-medium">Base URL</span>
        <input
          type="url"
          value={values.baseUrl}
          readOnly={isClusterProxy}
          onChange={(e) => onChange({ baseUrl: e.target.value })}
          placeholder="https://prometheus.internal.corp"
          className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs read-only:bg-muted/40"
        />
      </label>

      {needsCredential && (
        <div className="space-y-2">
          <div className="flex flex-wrap items-end gap-2">
            <label className="min-w-[220px] flex-1 space-y-1 text-xs">
              <span className="font-medium">Credential (from Credential Store)</span>
              <select
                aria-label="Credential"
                value={values.credentialId ?? ''}
                onChange={(e) => onChange({ credentialId: e.target.value ? Number(e.target.value) : null })}
                className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
              >
                <option value="">Select a credential…</option>
                {credentials.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name} ({sourceKindBadge(c.source_kind)})
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              onClick={() => setCreatingCred((v) => !v)}
              className="rounded-md border border-border px-2.5 py-1.5 text-xs font-medium text-foreground hover:bg-muted"
            >
              {creatingCred ? 'Hide credential form' : '+ Create credential…'}
            </button>
          </div>
          {creatingCred && (
            <InlineCreateCredential
              authMode={values.authMode}
              onCreated={(cred) => {
                onCredentialCreated(cred)
                onChange({ credentialId: cred.id })
                setCreatingCred(false)
              }}
              onCancel={() => setCreatingCred(false)}
            />
          )}
        </div>
      )}

      <div className="grid gap-3 sm:grid-cols-3">
        <label className="space-y-1 text-xs">
          <span className="font-medium">Tenant Label</span>
          <input
            type="text"
            value={values.tenantLabel}
            readOnly={isClusterProxy}
            onChange={(e) => onChange({ tenantLabel: e.target.value })}
            placeholder="namespace"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs read-only:bg-muted/40"
          />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Allowed Values (comma-separated)</span>
          <input
            type="text"
            value={values.tenantValuesInput}
            onChange={(e) => onChange({ tenantValuesInput: e.target.value })}
            placeholder="automatos, payments"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Min Refresh Interval (seconds, optional)</span>
          <input
            type="number"
            min={1}
            value={values.minIntervalInput}
            onChange={(e) => onChange({ minIntervalInput: e.target.value })}
            placeholder="Default"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <label className="flex items-center gap-2 text-xs">
          <input
            type="checkbox"
            checked={values.isEnabled}
            onChange={(e) => onChange({ isEnabled: e.target.checked })}
          />
          <span>Enabled for dashboards &amp; alerts</span>
        </label>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onSubmit}
            className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50"
          >
            {busy ? 'Saving…' : editing ? 'Save Datasource' : 'Connect Datasource'}
          </button>
        </div>
      </div>
    </div>
  )
}
