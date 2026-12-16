'use client'

/**
 * PRD-309 Wave 1 — External secret source fields for Settings → Credentials ("Add a credential"):
 * lets workspace managers bind a credential to AWS Secrets Manager (IAM Role + ExternalId) or
 * Azure Key Vault (AKS Workload Identity) with zero secret bytes copied into Automatos Postgres.
 */
import { useState } from 'react'
import { useWorkspace } from '@/hooks/use-workspace'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { isSaaS } from '@/lib/auth-edition'
import type { CredentialSourceKind, CredentialType } from '@/lib/api/credentials'

import { plainFields } from './credential-model'

export interface ExternalSourceDraft {
  readonly secretArn: string
  readonly region: string
  readonly roleArn: string
  readonly versionStage: string
  readonly vaultUrl: string
  readonly secretName: string
  readonly secretVersion: string
  readonly jsonKey: string
}

export const EMPTY_EXTERNAL: ExternalSourceDraft = {
  secretArn: '',
  region: '',
  roleArn: '',
  versionStage: '',
  vaultUrl: '',
  secretName: '',
  secretVersion: '',
  jsonKey: '',
}

const SOURCE_OPTIONS: readonly { readonly value: CredentialSourceKind; readonly label: string }[] = [
  { value: 'internal_encrypted', label: 'Stored in Automatos (encrypted)' },
  { value: 'aws_secrets_manager', label: 'AWS Secrets Manager (IAM Role / Pod Identity)' },
  { value: 'azure_key_vault', label: 'Azure Key Vault (AKS Workload Identity)' },
]

export function SourceKindSelector({
  value,
  onChange,
}: {
  readonly value: CredentialSourceKind
  readonly onChange: (next: CredentialSourceKind) => void
}) {
  const options = isSaaS
    ? SOURCE_OPTIONS.filter((opt) => opt.value !== 'azure_key_vault')
    : SOURCE_OPTIONS
  return (
    <div className="flex flex-col gap-1.5" data-testid="credential-source-selector">
      <label htmlFor="credential-source-kind" className="text-[13px] font-medium text-foreground">
        Secret source
      </label>
      <select
        id="credential-source-kind"
        value={value}
        onChange={(e) => onChange(e.target.value as CredentialSourceKind)}
        className="h-9 rounded-md border border-input bg-background px-3 text-[13px] text-foreground"
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
      {value !== 'internal_encrypted' && (
        <p className="m-0 text-[12px] text-muted-foreground">
          Zero secret values are stored in Automatos Postgres — secrets are resolved just-in-time at runtime via cloud identity.
        </p>
      )}
    </div>
  )
}

export function ExternalSourceFields({
  sourceKind,
  type,
  external,
  plainData,
  onChangeExternal,
  onChangePlain,
}: {
  readonly sourceKind: Exclude<CredentialSourceKind, 'internal_encrypted'>
  readonly type: CredentialType | null | undefined
  readonly external: ExternalSourceDraft
  readonly plainData: Readonly<Record<string, unknown>>
  readonly onChangeExternal: (patch: Partial<ExternalSourceDraft>) => void
  readonly onChangePlain: (name: string, value: string) => void
}) {
  const { workspaceId } = useWorkspace()
  const [copiedExternalId, setCopiedExternalId] = useState(false)
  const nonSecret = type ? plainFields(type.schema_definition) : []

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-border/80 bg-muted/20 p-3.5" data-testid="external-source-fields">
      {sourceKind === 'aws_secrets_manager' ? (
        <>
          <div className="flex flex-col gap-1">
            <label htmlFor="aws-secret-arn" className="text-[13px] font-medium">Secret ARN *</label>
            <Input
              id="aws-secret-arn"
              placeholder="arn:aws:secretsmanager:eu-north-1:123456789012:secret:my-app/prom-token"
              value={external.secretArn}
              onChange={(e) => onChangeExternal({ secretArn: e.target.value })}
            />
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor="aws-role-arn" className="text-[13px] font-medium">IAM Role ARN *</label>
              <Input
                id="aws-role-arn"
                placeholder="arn:aws:iam::123456789012:role/my-secrets-reader"
                value={external.roleArn}
                onChange={(e) => onChangeExternal({ roleArn: e.target.value })}
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="aws-region" className="text-[13px] font-medium">AWS Region (optional)</label>
              <Input
                id="aws-region"
                placeholder="eu-north-1 (defaults to ARN region)"
                value={external.region}
                onChange={(e) => onChangeExternal({ region: e.target.value })}
              />
            </div>
          </div>
          {workspaceId && (
            <div className="flex items-center justify-between gap-2 rounded bg-muted/60 px-2.5 py-1.5" data-testid="aws-external-id-hint">
              <p className="m-0 font-mono text-[11.5px] text-muted-foreground">
                Trust policy ExternalId: <span className="text-foreground">{workspaceId}</span>
              </p>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="h-6 px-2 text-[11px]"
                onClick={() => {
                  void navigator.clipboard?.writeText(workspaceId)
                  setCopiedExternalId(true)
                  setTimeout(() => setCopiedExternalId(false), 1500)
                }}
              >
                {copiedExternalId ? 'Copied' : 'Copy'}
              </Button>
            </div>
          )}
        </>
      ) : (
        <>
          <div className="flex flex-col gap-1">
            <label htmlFor="azure-vault-url" className="text-[13px] font-medium">Key Vault URL *</label>
            <Input
              id="azure-vault-url"
              placeholder="https://my-customer-vault.vault.azure.net"
              value={external.vaultUrl}
              onChange={(e) => onChangeExternal({ vaultUrl: e.target.value })}
            />
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor="azure-secret-name" className="text-[13px] font-medium">Secret Name *</label>
              <Input
                id="azure-secret-name"
                placeholder="prometheus-bearer-token"
                value={external.secretName}
                onChange={(e) => onChangeExternal({ secretName: e.target.value })}
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="azure-secret-version" className="text-[13px] font-medium">Version ID (optional)</label>
              <Input
                id="azure-secret-version"
                placeholder="32-char hex (latest if blank)"
                value={external.secretVersion}
                onChange={(e) => onChangeExternal({ secretVersion: e.target.value })}
              />
            </div>
          </div>
        </>
      )}

      <div className="flex flex-col gap-1">
        <label htmlFor="external-json-key" className="text-[13px] font-medium">JSON key (optional)</label>
        <Input
          id="external-json-key"
          placeholder="e.g. token or current (if secret stores a JSON object)"
          value={external.jsonKey}
          onChange={(e) => onChangeExternal({ jsonKey: e.target.value })}
        />
      </div>

      {nonSecret.length > 0 && (
        <div className="flex flex-col gap-2 border-t border-border/60 pt-2.5">
          <p className="m-0 text-[12px] font-medium text-muted-foreground">Non-secret connection fields</p>
          {nonSecret.map((field) => (
            <div key={field.name} className="flex flex-col gap-1">
              <label htmlFor={`plain-${field.name}`} className="text-[13px] font-medium">
                {field.displayName}{field.required ? ' *' : ''}
              </label>
              <Input
                id={`plain-${field.name}`}
                placeholder={field.placeholder ?? ''}
                value={String(plainData[field.name] ?? '')}
                onChange={(e) => onChangePlain(field.name, e.target.value)}
              />
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
