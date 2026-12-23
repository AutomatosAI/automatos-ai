'use client'

/**
 * PRD-309 Wave 2 — Inline "Create credential…" subform for Telemetry Datasources
 * (Local Encrypted, AWS Secrets Manager, or Azure Key Vault on non-SaaS installs). Creating goes through
 * step-up (`useCredentialRequests`): a hosted person whose sign-in is old confirms it's them.
 */
import { useState } from 'react'

import { useCredentialRequests, type CreateCredential } from '@/components/shared/credentials/use-credential-requests'
import { useWorkspace } from '@/hooks/use-workspace'
import { isSaaS } from '@/lib/auth-edition'
import { useRequireFreshStepUp } from '@/lib/theme-host/api'
import {
  listCredentialTypes,
  type Credential,
  type CredentialSourceKind,
  type CredentialType,
} from '@/lib/api/credentials'
import type { TelemetryAuthMode } from '@/lib/api/datasources'

const AUTH_TYPE_FOR_MODE: Partial<Record<TelemetryAuthMode, string>> = {
  bearer: 'telemetry_bearer_token',
  proxy_token: 'telemetry_bearer_token',
  basic: 'telemetry_basic_auth',
  header: 'telemetry_custom_header',
}

interface InlineFields {
  readonly token: string
  readonly username: string
  readonly password: string
  readonly headerName: string
  readonly headerValue: string
  readonly secretArn: string
  readonly roleArn: string
  readonly vaultUrl: string
  readonly secretName: string
}

const EMPTY_FIELDS: InlineFields = {
  token: '', username: '', password: '', headerName: '', headerValue: '',
  secretArn: '', roleArn: '', vaultUrl: '', secretName: '',
}

async function submitInlineCredential(
  createCredential: CreateCredential,
  name: string,
  authMode: TelemetryAuthMode,
  sourceKind: CredentialSourceKind,
  fields: InlineFields,
): Promise<Credential> {
  const targetTypeName = AUTH_TYPE_FOR_MODE[authMode] ?? 'telemetry_bearer_token'
  const types: CredentialType[] = await listCredentialTypes({ active_only: true })
  const credType = types.find((t) => t.name === targetTypeName)
  if (!credType) throw new Error(`Credential type "${targetTypeName}" is unavailable.`)

  if (sourceKind === 'internal_encrypted') {
    const credential_data =
      authMode === 'basic'
        ? { username: fields.username.trim(), password: fields.password }
        : authMode === 'header'
          ? { header_name: fields.headerName.trim(), header_value: fields.headerValue }
          : { token: fields.token.trim() }
    return createCredential({
      name: name.trim(),
      credential_type_id: credType.id,
      source_kind: 'internal_encrypted',
      credential_data,
    })
  }
  const plain_fields: Record<string, string> =
    authMode === 'basic'
      ? { username: fields.username.trim() }
      : authMode === 'header'
        ? { header_name: fields.headerName.trim() }
        : {}
  const external_source_config =
    sourceKind === 'aws_secrets_manager'
      ? { secret_arn: fields.secretArn.trim(), ...(fields.roleArn.trim() ? { role_arn: fields.roleArn.trim() } : {}), plain_fields }
      : { vault_url: fields.vaultUrl.trim(), secret_name: fields.secretName.trim(), plain_fields }
  return createCredential({
    name: name.trim(),
    credential_type_id: credType.id,
    source_kind: sourceKind,
    external_source_config,
  })
}

function LocalSecretField({
  authMode,
  fields,
  onPatch,
}: {
  readonly authMode: TelemetryAuthMode
  readonly fields: InlineFields
  readonly onPatch: (patch: Partial<InlineFields>) => void
}) {
  if (authMode === 'basic') {
    return (
      <label className="block space-y-1">
        <span className="font-medium">Password</span>
        <input
          type="password"
          value={fields.password}
          onChange={(e) => onPatch({ password: e.target.value })}
          className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
        />
      </label>
    )
  }
  if (authMode === 'header') {
    return (
      <label className="block space-y-1">
        <span className="font-medium">Header Value</span>
        <input
          type="password"
          value={fields.headerValue}
          onChange={(e) => onPatch({ headerValue: e.target.value })}
          className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
        />
      </label>
    )
  }
  return (
    <label className="block space-y-1">
      <span className="font-medium">Bearer Token</span>
      <input
        type="password"
        value={fields.token}
        onChange={(e) => onPatch({ token: e.target.value })}
        placeholder="Secret token (stored encrypted)"
        className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
      />
    </label>
  )
}

function ExternalVaultFields({
  sourceKind,
  fields,
  workspaceId,
  onPatch,
}: {
  readonly sourceKind: CredentialSourceKind
  readonly fields: InlineFields
  readonly workspaceId: string | null | undefined
  readonly onPatch: (patch: Partial<InlineFields>) => void
}) {
  if (sourceKind === 'aws_secrets_manager') {
    return (
      <div className="space-y-2">
        <div className="grid gap-2 sm:grid-cols-2">
          <label className="space-y-1">
            <span className="font-medium">Secret ARN</span>
            <input
              type="text"
              value={fields.secretArn}
              onChange={(e) => onPatch({ secretArn: e.target.value })}
              placeholder="arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom"
              className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium">IAM Role ARN</span>
            <input
              type="text"
              value={fields.roleArn}
              onChange={(e) => onPatch({ roleArn: e.target.value })}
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
    )
  }
  return (
    <div className="grid gap-2 sm:grid-cols-2">
      <label className="space-y-1">
        <span className="font-medium">Key Vault URL</span>
        <input
          type="url"
          value={fields.vaultUrl}
          onChange={(e) => onPatch({ vaultUrl: e.target.value })}
          placeholder="https://my-vault.vault.azure.net"
          className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
        />
      </label>
      <label className="space-y-1">
        <span className="font-medium">Secret Name</span>
        <input
          type="text"
          value={fields.secretName}
          onChange={(e) => onPatch({ secretName: e.target.value })}
          placeholder="prom-bearer-token"
          className="w-full rounded border border-border bg-background px-2 py-1 text-xs"
        />
      </label>
    </div>
  )
}

export function InlineCreateCredential({
  authMode,
  onCreated,
  onCancel,
}: {
  readonly authMode: TelemetryAuthMode
  readonly onCreated: (cred: Credential) => void
  readonly onCancel: () => void
}) {
  useRequireFreshStepUp(true)
  const { workspaceId } = useWorkspace()
  const [name, setName] = useState('')
  const [sourceKind, setSourceKind] = useState<CredentialSourceKind>('internal_encrypted')
  const [fields, setFields] = useState<InlineFields>(EMPTY_FIELDS)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { create } = useCredentialRequests()
  const targetTypeName = AUTH_TYPE_FOR_MODE[authMode] ?? 'telemetry_bearer_token'
  const patchFields = (patch: Partial<InlineFields>) => setFields((prev) => ({ ...prev, ...patch }))

  const handleCreate = async () => {
    setError(null)
    if (!name.trim()) { setError('Credential name is required.'); return }
    setSaving(true)
    try { onCreated(await submitInlineCredential(create, name, authMode, sourceKind, fields)) }
    catch (err) { setError(err instanceof Error ? err.message : 'Failed to create credential.') }
    finally { setSaving(false) }
  }

  return (
    <div className="space-y-2.5 rounded-md border border-border bg-muted/30 p-3 text-xs" data-testid="inline-create-credential">
      <div className="flex items-center justify-between">
        <span className="font-semibold text-foreground">Create credential ({targetTypeName})</span>
        <button type="button" onClick={onCancel} className="text-muted-foreground hover:text-foreground">Cancel</button>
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
          <input type="text" value={fields.username} onChange={(e) => patchFields({ username: e.target.value })} className="w-full rounded border border-border bg-background px-2 py-1 text-xs" />
        </label>
      )}
      {authMode === 'header' && (
        <label className="block space-y-1">
          <span className="font-medium">Header Name</span>
          <input type="text" value={fields.headerName} onChange={(e) => patchFields({ headerName: e.target.value })} placeholder="X-Scope-OrgID" className="w-full rounded border border-border bg-background px-2 py-1 text-xs" />
        </label>
      )}
      {sourceKind === 'internal_encrypted' ? (
        <LocalSecretField authMode={authMode} fields={fields} onPatch={patchFields} />
      ) : (
        <ExternalVaultFields sourceKind={sourceKind} fields={fields} workspaceId={workspaceId} onPatch={patchFields} />
      )}
      <button type="button" disabled={saving} onClick={() => void handleCreate()} className="rounded bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground disabled:opacity-50">
        {saving ? 'Creating…' : 'Save & Select Credential'}
      </button>
    </div>
  )
}
