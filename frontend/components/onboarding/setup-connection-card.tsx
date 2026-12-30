'use client'

/**
 * Track B (IDEA-068) — Inline A2UI guided setup card (`setup_connection@1`).
 *
 * Security invariants:
 * - Zero secrets ever enter chat messages, React URL state, or localStorage.
 * - Submits directly to `POST /api/credentials/guided-setup` (enforcing step-up + workspace:manage).
 * - Immediately clears secret field values from component memory after submit.
 * - Deep links are strictly exact server-pinned HTTPS URLs (`rel="noopener noreferrer"`).
 * - Non-admins see a read-only notice (no secret form rendered).
 * - Supports Enterprise PRD-309 Vault-Ref mode (`aws_secrets_manager` / `azure_key_vault`) with
 *   required `role_arn` / `vault_url` and non-secret `plain_fields` (zero plaintext secrets sent).
 */
import { useCallback, useEffect, useId, useRef, useState, type FormEvent } from 'react'
import { AlertCircle, CheckCircle2, ExternalLink, KeyRound, Loader2, ShieldCheck } from 'lucide-react'
import { AwsAmplifySetupSection } from '@/components/onboarding/aws-amplify-setup-section'
import { FirebaseOAuthSection } from '@/components/onboarding/firebase-oauth-section'
import { stepUpRefusalOf } from '@/components/shared/credentials/use-credential-requests'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { apiClient } from '@/lib/api-client'
import { isEnterprise } from '@/lib/edition-name'
import { useStepUp } from '@/lib/theme-host/api'
import type { TurnSetupConnection, TurnSetupField } from '@/types'

const ALLOWED_DEEP_LINK_URLS = new Set([
  'https://app.docker.com/settings/personal-access-tokens',
  'https://console.aws.amazon.com/amplify/',
  'https://console.aws.amazon.com/amplify/home',
  'https://console.aws.amazon.com/cloudformation/',
  'https://console.aws.amazon.com/cloudformation/home',
  'https://console.firebase.google.com/',
  'https://dash.cloudflare.com/profile/api-tokens',
  'https://github.com/settings/apps',
  'https://id.atlassian.com/manage-profile/security/api-tokens',
])

const ALLOWED_AWS_CONSOLE_PREFIXES = ['/amplify/', '/cloudformation/']

export function isAllowedSetupDeepLink(url: string): boolean {
  const cleaned = (url || '').trim()
  if (!cleaned) return false
  try {
    const parsed = new URL(cleaned)
    if (parsed.protocol !== 'https:' || parsed.username || parsed.password || parsed.port) {
      return false
    }
    if (
      parsed.hostname === 'console.aws.amazon.com' &&
      ALLOWED_AWS_CONSOLE_PREFIXES.some((prefix) => parsed.pathname.startsWith(prefix))
    ) {
      return true
    }
    return ALLOWED_DEEP_LINK_URLS.has(cleaned) && !parsed.search && !parsed.hash
  } catch {
    return false
  }
}

export interface GuidedSetupCompleteEvent {
  readonly type: 'setup_connection_completed'
  readonly credential_type: string
  readonly display_name: string
  readonly credential_id: number
  readonly source_kind: string
}

export interface SetupConnectionCardProps {
  readonly setup: TurnSetupConnection
  readonly canManage: boolean
  readonly alreadyConnected?: boolean
  readonly onConnected?: (event: GuidedSetupCompleteEvent) => void
}

type SourceKind = 'local' | 'aws_secrets_manager' | 'azure_key_vault'

interface VaultFormState {
  readonly secretId: string
  readonly regionOrVaultUrl: string
  readonly roleArn: string
  readonly plainFields: Record<string, string>
}

const EMPTY_VAULT: VaultFormState = {
  secretId: '',
  regionOrVaultUrl: '',
  roleArn: '',
  plainFields: {},
}

function plainSetupFields(fields: readonly TurnSetupField[]): TurnSetupField[] {
  return fields.filter((f) => f.kind === 'text' || f.kind === 'url')
}

function buildGuidedSetupPayload(
  setup: TurnSetupConnection,
  sourceKind: SourceKind,
  localValues: Record<string, string>,
  vault: VaultFormState,
) {
  if (sourceKind === 'local') {
    return {
      credential_type: setup.credentialType,
      slot_name: setup.slotName ?? undefined,
      source_kind: 'local',
      fields: localValues,
    }
  }
  const plain: Record<string, string> = {}
  for (const field of plainSetupFields(setup.fields)) {
    const trimmed = (vault.plainFields[field.name] ?? '').trim()
    if (trimmed) plain[field.name] = trimmed
  }
  const extConfig =
    sourceKind === 'aws_secrets_manager'
      ? {
          secret_arn: vault.secretId.trim(),
          role_arn: vault.roleArn.trim(),
          ...(vault.regionOrVaultUrl.trim() ? { region: vault.regionOrVaultUrl.trim() } : {}),
          ...(Object.keys(plain).length > 0 ? { plain_fields: plain } : {}),
        }
      : {
          vault_url: vault.regionOrVaultUrl.trim(),
          secret_name: vault.secretId.trim(),
          ...(Object.keys(plain).length > 0 ? { plain_fields: plain } : {}),
        }
  return {
    credential_type: setup.credentialType,
    slot_name: setup.slotName ?? undefined,
    source_kind: sourceKind,
    fields: {},
    external_source_config: extConfig,
  }
}

function ConnectedSetupCard({ setup }: { readonly setup: TurnSetupConnection }) {
  return (
    <div
      data-testid="setup-connection-card"
      data-credential-type={setup.credentialType}
      data-state="connected"
      className="max-w-md rounded-xl border border-border bg-card/60 p-4 space-y-2"
    >
      <div className="flex items-center gap-2">
        <CheckCircle2 className="h-4 w-4 shrink-0 text-success" aria-hidden="true" />
        <span className="text-sm font-medium text-foreground">{setup.displayName} connected</span>
      </div>
      <p data-testid="setup-connection-done" className="text-xs text-muted-foreground">
        Saved directly to your encrypted workspace vault. Auto can use it now.
      </p>
    </div>
  )
}

function FieldInputRow({
  prefix,
  field,
  value,
  onChange,
}: {
  readonly prefix: string
  readonly field: TurnSetupField
  readonly value: string
  readonly onChange: (next: string) => void
}) {
  const inputId = `${prefix}-${field.name}`
  return (
    <div className="space-y-1">
      <Label htmlFor={inputId} className="text-xs">
        {field.label}
        {field.required && <span className="ml-0.5 text-destructive">*</span>}
      </Label>
      {field.kind === 'secret_multiline' ? (
        <textarea
          id={inputId}
          required={field.required}
          rows={3}
          autoComplete="off"
          spellCheck={false}
          placeholder={field.placeholder}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="w-full rounded-md border border-input bg-background px-3 py-2 font-mono text-xs text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        />
      ) : (
        <Input
          id={inputId}
          type={field.kind === 'secret' ? 'password' : field.kind === 'url' ? 'url' : 'text'}
          required={field.required}
          autoComplete="off"
          placeholder={field.placeholder}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="h-9 text-xs"
        />
      )}
    </div>
  )
}

function LocalSetupFields({
  idPrefix,
  setup,
  values,
  onChange,
}: {
  readonly idPrefix: string
  readonly setup: TurnSetupConnection
  readonly values: Record<string, string>
  readonly onChange: (name: string, next: string) => void
}) {
  return (
    <>
      {setup.fields.map((field) => (
        <FieldInputRow
          key={field.name}
          prefix={`${idPrefix}-setup-${setup.credentialType}`}
          field={field}
          value={values[field.name] ?? ''}
          onChange={(next) => onChange(field.name, next)}
        />
      ))}
    </>
  )
}

function ExternalVaultFields({
  idPrefix,
  setup,
  sourceKind,
  vault,
  onChange,
}: {
  readonly idPrefix: string
  readonly setup: TurnSetupConnection
  readonly sourceKind: 'aws_secrets_manager' | 'azure_key_vault'
  readonly vault: VaultFormState
  readonly onChange: (patch: Partial<VaultFormState>) => void
}) {
  const isAws = sourceKind === 'aws_secrets_manager'
  const plains = plainSetupFields(setup.fields)
  return (
    <div className="space-y-2">
      <div className="space-y-1">
        <Label htmlFor={`${idPrefix}-ext-id-${setup.credentialType}`} className="text-xs">
          {isAws ? 'AWS Secret ARN' : 'Azure Secret Name'}
          <span className="ml-0.5 text-destructive">*</span>
        </Label>
        <Input
          id={`${idPrefix}-ext-id-${setup.credentialType}`}
          required
          autoComplete="off"
          value={vault.secretId}
          onChange={(e) => onChange({ secretId: e.target.value })}
          placeholder={
            isAws
              ? 'arn:aws:secretsmanager:eu-west-2:123456789012:secret:my-secret-AbCdEf'
              : 'sandbox-token'
          }
          className="h-9 text-xs"
        />
      </div>
      {isAws && (
        <div className="space-y-1">
          <Label htmlFor={`${idPrefix}-ext-role-${setup.credentialType}`} className="text-xs">
            AWS IAM Role ARN
            <span className="ml-0.5 text-destructive">*</span>
          </Label>
          <Input
            id={`${idPrefix}-ext-role-${setup.credentialType}`}
            required
            autoComplete="off"
            value={vault.roleArn}
            onChange={(e) => onChange({ roleArn: e.target.value })}
            placeholder="arn:aws:iam::123456789012:role/my-workspace-secrets-reader"
            className="h-9 text-xs"
          />
        </div>
      )}
      <div className="space-y-1">
        <Label htmlFor={`${idPrefix}-ext-loc-${setup.credentialType}`} className="text-xs">
          {isAws ? 'AWS Region (optional)' : 'Key Vault URL'}
          {!isAws && <span className="ml-0.5 text-destructive">*</span>}
        </Label>
        <Input
          id={`${idPrefix}-ext-loc-${setup.credentialType}`}
          required={!isAws}
          autoComplete="off"
          value={vault.regionOrVaultUrl}
          onChange={(e) => onChange({ regionOrVaultUrl: e.target.value })}
          placeholder={isAws ? 'eu-west-2' : 'https://my-vault.vault.azure.net'}
          className="h-9 text-xs"
        />
      </div>
      {plains.map((field) => (
        <FieldInputRow
          key={field.name}
          prefix={`${idPrefix}-ext-plain-${setup.credentialType}`}
          field={field}
          value={vault.plainFields[field.name] ?? ''}
          onChange={(next) =>
            onChange({ plainFields: { ...vault.plainFields, [field.name]: next } })
          }
        />
      ))}
    </div>
  )
}

function SetupGuideHeader({ setup, safeLink }: { readonly setup: TurnSetupConnection; readonly safeLink: string | null }) {
  return (
    <>
      {setup.setupSteps.length > 0 && (
        <ol className="list-decimal space-y-1 pl-5 text-xs text-foreground/85">
          {setup.setupSteps.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ol>
      )}
      {setup.requiredScopes.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {setup.requiredScopes.map((scope) => (
            <span key={scope} className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground">
              {scope}
            </span>
          ))}
        </div>
      )}
      {safeLink && (
        <a
          href={safeLink}
          target="_blank"
          rel="noopener noreferrer"
          data-testid="setup-connection-deep-link"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-primary underline underline-offset-2 hover:opacity-90"
        >
          <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
          {setup.deepLinkLabel}
        </a>
      )}
    </>
  )
}

interface GuidedSetupResponse {
  connected: boolean
  credential_id: number
  credential_type: string
  display_name: string
  source_kind: string
  resume_event?: GuidedSetupCompleteEvent
}

async function postGuidedSetup(payload: Record<string, unknown>): Promise<GuidedSetupResponse> {
  return apiClient.request<GuidedSetupResponse>('/api/credentials/guided-setup', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

function ProviderSetupExtras({
  setup,
  values,
  sourceKind,
}: {
  readonly setup: TurnSetupConnection
  readonly values: Record<string, string>
  readonly sourceKind: SourceKind
}) {
  if (sourceKind !== 'local') return null
  if (setup.credentialType === 'google_firebase_hosting') {
    return (
      <FirebaseOAuthSection
        projectId={values.project_id ?? ''}
        siteId={values.site_id ?? ''}
        slotName={setup.slotName}
      />
    )
  }
  if (setup.credentialType === 'aws_amplify_hosting') {
    return <AwsAmplifySetupSection />
  }
  return null
}

export function SetupConnectionCard({
  setup,
  canManage,
  alreadyConnected = false,
  onConnected,
}: SetupConnectionCardProps) {
  const idPrefix = useId()
  const [connected, setConnected] = useState(alreadyConnected)
  const justSavedRef = useRef(false)
  const [sourceKind, setSourceKind] = useState<SourceKind>('local')
  const [values, setValues] = useState<Record<string, string>>({})
  const [vault, setVault] = useState<VaultFormState>(EMPTY_VAULT)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const submitWithStepUp = useStepUp(postGuidedSetup)

  const clearSecrets = useCallback(() => {
    setValues({})
    setVault(EMPTY_VAULT)
  }, [])

  useEffect(() => {
    if (alreadyConnected) {
      justSavedRef.current = false
      clearSecrets()
      setConnected(true)
    } else if (!justSavedRef.current) {
      setConnected(false)
    }
  }, [alreadyConnected, clearSecrets])

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    if (!canManage || submitting) return
    setSubmitting(true)
    setError(null)
    const payload = buildGuidedSetupPayload(setup, sourceKind, values, vault)
    try {
      const res = await submitWithStepUp(payload)
      justSavedRef.current = true
      setConnected(true)
      onConnected?.(
        res.resume_event ?? {
          type: 'setup_connection_completed',
          credential_type: res.credential_type,
          display_name: res.display_name,
          credential_id: res.credential_id,
          source_kind: res.source_kind,
        },
      )
    } catch (err) {
      const mapped = stepUpRefusalOf(err)
      setError(mapped instanceof Error ? mapped.message : `Failed to save ${setup.displayName} credentials.`)
    } finally {
      clearSecrets()
      setSubmitting(false)
    }
  }

  if (connected) return <ConnectedSetupCard setup={setup} />
  const safeLink = isAllowedSetupDeepLink(setup.deepLinkUrl) ? setup.deepLinkUrl.trim() : null

  return (
    <div
      data-testid="setup-connection-card"
      data-credential-type={setup.credentialType}
      data-state="idle"
      className="max-w-md rounded-xl border border-border bg-card/60 p-4 space-y-3"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <KeyRound className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
          <span className="text-sm font-medium text-foreground">Connect {setup.displayName}</span>
        </div>
        <span className="inline-flex items-center gap-1 rounded-full bg-muted px-2 py-0.5 text-[11px] text-muted-foreground">
          <ShieldCheck className="h-3 w-3" aria-hidden="true" />
          Encrypted vault
        </span>
      </div>
      {setup.reason && <p className="text-xs text-muted-foreground">{setup.reason}</p>}
      {!canManage ? (
        <p data-testid="setup-connection-readonly" className="text-xs text-muted-foreground">
          Ask a workspace owner or admin to connect {setup.displayName} in Settings → Credentials.
        </p>
      ) : (
        <>
          <SetupGuideHeader setup={setup} safeLink={safeLink} />
          <ProviderSetupExtras setup={setup} values={values} sourceKind={sourceKind} />
          {isEnterprise && setup.supportsVaultRef && (
            <div className="space-y-1">
              <Label htmlFor={`${idPrefix}-source-${setup.credentialType}`} className="text-xs">Secret storage</Label>
              <select
                id={`${idPrefix}-source-${setup.credentialType}`}
                value={sourceKind}
                onChange={(e) => {
                  clearSecrets()
                  setSourceKind(e.target.value as SourceKind)
                }}
                className="h-9 w-full rounded-md border border-input bg-background px-2.5 text-xs text-foreground"
              >
                <option value="local">Workspace encrypted vault</option>
                <option value="aws_secrets_manager">AWS Secrets Manager (reference only)</option>
                <option value="azure_key_vault">Azure Key Vault (reference only)</option>
              </select>
            </div>
          )}
          <form onSubmit={handleSubmit} className="space-y-2.5">
            {sourceKind === 'local' ? (
              <LocalSetupFields
                idPrefix={idPrefix}
                setup={setup}
                values={values}
                onChange={(name, next) => setValues((prev) => ({ ...prev, [name]: next }))}
              />
            ) : (
              <ExternalVaultFields
                idPrefix={idPrefix}
                setup={setup}
                sourceKind={sourceKind}
                vault={vault}
                onChange={(patch) => setVault((prev) => ({ ...prev, ...patch }))}
              />
            )}
            {error && (
              <div
                role="alert"
                data-testid="setup-connection-error"
                className="flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 p-2 text-xs text-destructive"
              >
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{error}</span>
              </div>
            )}
            <Button type="submit" size="sm" disabled={submitting} data-testid="setup-connection-submit" className="w-full">
              {submitting ? (
                <>
                  <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  Saving to vault…
                </>
              ) : (
                `Save ${setup.displayName} securely`
              )}
            </Button>
          </form>
        </>
      )}
    </div>
  )
}
