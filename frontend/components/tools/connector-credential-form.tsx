'use client'

/**
 * The "Add a connection" form for `/tools` (PRD-296 Wave 4).
 *
 * Lets workspace admins create direct-auth credentials (GitHub App, GitHub PAT,
 * Generic API key, HTTP Basic, mTLS client cert, AWS IAM workload identity)
 * directly inside Tools & Integrations without leaving the page. Saving goes through step-up
 * (`useCredentialRequests`): a hosted person whose sign-in is old confirms it's them.
 */
import { useState, type CSSProperties, type FormEvent } from 'react'
import { KeyRound } from 'lucide-react'

import { useCredentialRequests } from '@/components/shared/credentials/use-credential-requests'
import { getCredentialTypeByName } from '@/lib/api/credentials'
import { useRequireFreshStepUp } from '@/lib/theme-host/api'
import { ADD_CONNECTION } from './developer-copy'

interface FieldSpec {
  readonly key: string
  readonly label: string
  readonly kind: 'text' | 'password' | 'textarea' | 'select'
  readonly required?: boolean
  readonly secret?: boolean
  readonly placeholder?: string
  readonly defaultValue?: string
  readonly options?: readonly string[]
}

interface DriverSpec {
  readonly typeName: string
  readonly label: string
  readonly hint: string
  readonly fields: readonly FieldSpec[]
}

export const DIRECT_AUTH_DRIVERS: readonly DriverSpec[] = [
  {
    typeName: 'github_app',
    label: 'GitHub App (Recommended for Repos & Sandboxes)',
    hint: 'Mints 1-hour installation tokens inside your boundary for both API packs and Git Proxy pushes.',
    fields: [
      { key: 'app_id', label: 'App ID', kind: 'text', required: true, placeholder: '123456' },
      { key: 'installation_id', label: 'Installation ID', kind: 'text', required: true, placeholder: '98765432' },
      { key: 'private_key_pem', label: 'Private Key (PEM)', kind: 'textarea', required: true, secret: true, placeholder: 'Paste PEM-encoded RSA private key' },
      { key: 'allowed_repositories', label: 'Allowed Repositories (optional, comma-separated)', kind: 'text', placeholder: 'owner/repo-a, owner/repo-b' },
      { key: 'api_base_url', label: 'GitHub API Base URL (optional, for GHE)', kind: 'text', placeholder: 'https://api.github.com' },
    ],
  },
  {
    typeName: 'github_api',
    label: 'GitHub Personal Access Token',
    hint: 'Direct bearer token for GitHub API or sandbox repository access.',
    fields: [
      { key: 'access_token', label: 'Personal Access Token', kind: 'password', required: true, placeholder: 'github_pat_... or ghp_...' },
    ],
  },
  {
    typeName: 'generic_api',
    label: 'Generic API Key / Bearer Token',
    hint: 'Works with custom declarative HTTP packs (v1/v2) over HTTPS.',
    fields: [
      { key: 'base_url', label: 'Base URL (HTTPS)', kind: 'text', required: true, placeholder: 'https://api.example.com' },
      { key: 'api_key', label: 'API Key or Bearer Token', kind: 'password', required: true, placeholder: 'sk-...' },
      { key: 'auth_method', label: 'Auth Method', kind: 'select', required: true, defaultValue: 'bearer', options: ['bearer', 'header'] },
      { key: 'header_name', label: 'Header Name (if header auth)', kind: 'text', placeholder: 'X-API-Key' },
    ],
  },
  {
    typeName: 'http_basic_auth',
    label: 'HTTP Basic Auth',
    hint: 'Username & password or API token over HTTPS (e.g. Jira Cloud, internal APIs).',
    fields: [
      { key: 'base_url', label: 'Base URL (HTTPS)', kind: 'text', required: true, placeholder: 'https://your-org.atlassian.net' },
      { key: 'username', label: 'Username / Email', kind: 'text', required: true, placeholder: 'bot@example.com' },
      { key: 'password', label: 'Password / API Token', kind: 'password', required: true },
    ],
  },
  {
    typeName: 'mtls_client_cert',
    label: 'Mutual TLS (mTLS) Client Certificate',
    hint: 'Client certificate & private key for internal zero-trust endpoints.',
    fields: [
      { key: 'client_cert_pem', label: 'Client Certificate (PEM)', kind: 'textarea', required: true, placeholder: 'Paste PEM-encoded client certificate' },
      { key: 'client_key_pem', label: 'Client Private Key (PEM)', kind: 'textarea', required: true, secret: true, placeholder: 'Paste PEM-encoded client private key' },
      { key: 'ca_bundle_pem', label: 'CA Bundle (PEM, optional)', kind: 'textarea', placeholder: 'Paste PEM-encoded CA bundle (optional)' },
      { key: 'allowed_host', label: 'Allowed Host (optional)', kind: 'text', placeholder: 'internal.corp.example' },
    ],
  },
  {
    typeName: 'aws_iam_workload_identity',
    label: 'AWS IAM Workload Identity (SigV4)',
    hint: 'Short-lived STS role assumption for AWS services without static access keys.',
    fields: [
      { key: 'service', label: 'AWS Service', kind: 'text', required: true, placeholder: 's3' },
      { key: 'region', label: 'AWS Region', kind: 'text', required: true, placeholder: 'eu-west-2' },
      { key: 'role_arn', label: 'IAM Role ARN', kind: 'text', required: true, placeholder: 'arn:aws:iam::123456789012:role/automatos' },
      { key: 'allowed_host', label: 'Allowed Host (optional)', kind: 'text', placeholder: 's3.eu-west-2.amazonaws.com' },
    ],
  },
]

interface Props {
  onCreated: (name: string) => Promise<void>
  onCancel: () => void
}

function defaultsFor(spec: DriverSpec): Record<string, string> {
  const out: Record<string, string> = {}
  for (const field of spec.fields) {
    if (field.defaultValue) out[field.key] = field.defaultValue
  }
  return out
}

function CredentialFieldInput({
  field,
  value,
  onChange,
}: {
  field: FieldSpec
  value: string
  onChange: (next: string) => void
}) {
  const [revealed, setRevealed] = useState(false)
  const fullWidth = field.kind === 'textarea'
  const inputId = `connector-field-${field.key}`
  const maskStyle =
    field.secret && !revealed ? ({ WebkitTextSecurity: 'disc' } as CSSProperties) : undefined
  return (
    <div className={`space-y-1 ${fullWidth ? 'sm:col-span-2' : ''}`}>
      <div className="flex items-center justify-between font-medium text-foreground">
        <label htmlFor={inputId}>
          {field.label}
          {field.required && <span className="text-destructive"> *</span>}
        </label>
        {field.secret && (
          <button
            type="button"
            onClick={() => setRevealed((v) => !v)}
            className="text-[11px] font-normal text-muted-foreground hover:text-foreground"
          >
            {revealed ? 'Hide key' : 'Show key'}
          </button>
        )}
      </div>
      {field.kind === 'textarea' ? (
        <textarea
          id={inputId}
          aria-label={field.label}
          rows={3}
          required={field.required}
          spellCheck={false}
          autoComplete="off"
          style={maskStyle}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={field.placeholder}
          className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 font-mono text-[11px]"
        />
      ) : field.kind === 'select' ? (
        <select
          id={inputId}
          aria-label={field.label}
          value={value || field.defaultValue || ''}
          onChange={(e) => onChange(e.target.value)}
          className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs"
        >
          {(field.options ?? []).map((opt) => (
            <option key={opt} value={opt}>
              {opt}
            </option>
          ))}
        </select>
      ) : (
        <input
          id={inputId}
          aria-label={field.label}
          type={field.kind}
          required={field.required}
          autoComplete="off"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={field.placeholder}
          className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs"
        />
      )}
    </div>
  )
}

function buildCredentialPayload(spec: DriverSpec, values: Record<string, string>): { payload?: Record<string, string>; error?: string } {
  const payload: Record<string, string> = {}
  for (const field of spec.fields) {
    const val = (values[field.key] ?? '').trim()
    if (field.required && !val) return { error: `"${field.label}" is required.` }
    if (val) payload[field.key] = val
  }
  return { payload }
}

export function ConnectorCredentialForm({ onCreated, onCancel }: Props) {
  useRequireFreshStepUp(true)
  const [driverName, setDriverName] = useState<string>(DIRECT_AUTH_DRIVERS[0].typeName)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [values, setValues] = useState<Record<string, string>>(() => defaultsFor(DIRECT_AUTH_DRIVERS[0]))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { create } = useCredentialRequests()

  const spec = DIRECT_AUTH_DRIVERS.find((d) => d.typeName === driverName) ?? DIRECT_AUTH_DRIVERS[0]

  const switchDriver = (next: string) => {
    const nextSpec = DIRECT_AUTH_DRIVERS.find((d) => d.typeName === next) ?? DIRECT_AUTH_DRIVERS[0]
    setDriverName(nextSpec.typeName)
    setValues(defaultsFor(nextSpec))
    setError(null)
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    const trimmedName = name.trim()
    if (!trimmedName) return setError('Give this connection a short unique name.')
    const built = buildCredentialPayload(spec, values)
    if (built.error || !built.payload) return setError(built.error ?? 'Invalid connection fields.')

    setBusy(true)
    setError(null)
    try {
      const credType = await getCredentialTypeByName(spec.typeName)
      await create({
        name: trimmedName,
        credential_type_id: credType.id,
        credential_data: built.payload,
        environment: 'production',
        description: description.trim() || undefined,
      })
      await onCreated(trimmedName)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Could not save connection credential.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      data-testid="connector-credential-form"
      className="space-y-3 rounded-lg border border-border bg-muted/20 p-4 text-xs"
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 font-semibold text-foreground">
          <KeyRound className="h-3.5 w-3.5 text-primary" />
          {ADD_CONNECTION}
        </div>
        <span className="text-[11px] text-muted-foreground">Encrypted at rest · secrets masked on list views</span>
      </div>

      {error && (
        <div role="alert" className="rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-destructive">
          {error}
        </div>
      )}

      <div className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1">
          <span className="font-medium text-foreground">Connection Type</span>
          <select
            aria-label="Connection Type"
            value={spec.typeName}
            onChange={(e) => switchDriver(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs"
          >
            {DIRECT_AUTH_DRIVERS.map((d) => (
              <option key={d.typeName} value={d.typeName}>
                {d.label}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1">
          <span className="font-medium text-foreground">Connection Name</span>
          <input
            aria-label="Connection Name"
            type="text"
            required
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. acme-github-app"
            className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs"
          />
        </label>
      </div>

      <p className="text-[11px] text-muted-foreground">{spec.hint}</p>

      <div className="grid gap-3 sm:grid-cols-2">
        {spec.fields.map((field) => (
          <CredentialFieldInput
            key={field.key}
            field={field}
            value={values[field.key] ?? ''}
            onChange={(next) => setValues((prev) => ({ ...prev, [field.key]: next }))}
          />
        ))}

        <label className="space-y-1 sm:col-span-2">
          <span className="font-medium text-foreground">Description (optional)</span>
          <input
            aria-label="Description"
            type="text"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Which repository or service this connection is scoped to"
            className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-xs"
          />
        </label>
      </div>

      <div className="flex items-center justify-end gap-2 pt-1">
        <button
          type="button"
          onClick={onCancel}
          className="rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted"
        >
          Cancel
        </button>
        <button
          type="submit"
          disabled={busy}
          className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
        >
          {busy ? 'Saving…' : 'Save Connection'}
        </button>
      </div>
    </form>
  )
}
