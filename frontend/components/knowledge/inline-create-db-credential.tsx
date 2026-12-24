'use client'

/**
 * PRD-318 US-203.1 — Inline PostgreSQL / MySQL credential creation inside AddDatabaseModal,
 * so an admin can add their first database without leaving the dialog or losing form state.
 * Uses `useCredentialRequests` so step-up confirmation works automatically on hosted/enterprise.
 */
import { useEffect, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'

import { useCredentialRequests } from '@/components/shared/credentials/use-credential-requests'
import { Button } from '@/components/ui/button'
import { listCredentialTypes, type Credential, type CredentialType } from '@/lib/api/credentials'

import { errorReason, type DatabaseDialect } from './database-credential-helpers'

const PG_SSL_MODES = [
  { value: 'prefer', label: 'Prefer (default)' },
  { value: 'require', label: 'Require' },
  { value: 'verify-ca', label: 'Verify CA' },
  { value: 'verify-full', label: 'Verify Full' },
  { value: 'allow', label: 'Allow' },
  { value: 'disable', label: 'Disable' },
] as const

interface InlineCreateDbCredentialProps {
  readonly defaultDialect: DatabaseDialect
  readonly defaultName?: string
  readonly onCreated: (cred: Credential) => void
  readonly onCancel: () => void
}

function defaultPortFor(dialect: DatabaseDialect): string {
  return dialect === 'mysql' ? '3306' : '5432'
}

function findDbCredentialType(types: readonly CredentialType[], dialect: DatabaseDialect): CredentialType | undefined {
  const preferred = dialect === 'mysql' ? ['mysql_credentials', 'mysql'] : ['postgres_credentials', 'postgres']
  for (const name of preferred) {
    const match = types.find((t) => (t.name || '').toLowerCase() === name)
    if (match) return match
  }
  return undefined
}

interface DbFormState {
  dialect: DatabaseDialect
  name: string
  host: string
  port: string
  database: string
  user: string
  password: string
  sslMode: string
  sslEnabled: boolean
}

const INPUT_CLASS = 'w-full rounded border border-border bg-background px-2 py-1.5 text-xs'

function validateDbForm(form: DbFormState): string | null {
  const parsedPort = Number(form.port)
  if (!form.name.trim()) return 'Credential name is required.'
  if (!form.host.trim()) return 'Host is required.'
  if (!Number.isInteger(parsedPort) || parsedPort < 1 || parsedPort > 65535) {
    return 'Port must be a number between 1 and 65535.'
  }
  if (!form.database.trim()) return 'Database name is required.'
  if (!form.user.trim()) return 'User is required.'
  if (!form.password) return 'Password is required.'
  return null
}

async function createDbCredentialFromForm(
  form: DbFormState,
  create: ReturnType<typeof useCredentialRequests>['create'],
): Promise<Credential> {
  const rawTypes = await listCredentialTypes({ active_only: true })
  const types: CredentialType[] = Array.isArray(rawTypes)
    ? rawTypes
    : ((rawTypes as { items?: CredentialType[] })?.items ?? [])
  const credType = findDbCredentialType(types, form.dialect)
  if (!credType) {
    throw new Error(`No ${form.dialect === 'mysql' ? 'MySQL' : 'PostgreSQL'} credential type is available.`)
  }
  const credential_data: Record<string, unknown> = {
    host: form.host.trim(),
    port: Number(form.port),
    database: form.database.trim(),
    user: form.user.trim(),
    password: form.password,
    ...(form.dialect === 'mysql' ? { ssl_enabled: form.sslEnabled } : { ssl_mode: form.sslMode }),
  }
  const created = await create({
    name: form.name.trim(),
    credential_type_id: credType.id,
    source_kind: 'internal_encrypted',
    credential_data,
  })
  return {
    ...created,
    credential_type_name: created.credential_type_name || credType.name,
    credential_type_display_name: created.credential_type_display_name || credType.display_name,
  }
}

function TextField({
  label,
  ariaLabel,
  value,
  onChange,
  type = 'text',
  placeholder,
}: {
  readonly label: string
  readonly ariaLabel: string
  readonly value: string
  readonly onChange: (value: string) => void
  readonly type?: 'text' | 'number' | 'password'
  readonly placeholder?: string
}) {
  return (
    <label className="space-y-1">
      <span className="font-medium">{label}</span>
      <input
        type={type}
        aria-label={ariaLabel}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className={INPUT_CLASS}
      />
    </label>
  )
}

function SslField({
  form,
  onChange,
}: {
  readonly form: DbFormState
  readonly onChange: (patch: Partial<DbFormState>) => void
}) {
  if (form.dialect === 'mysql') {
    return (
      <label className="flex items-center gap-2 self-end pb-1.5">
        <input
          type="checkbox"
          aria-label="Require SSL"
          checked={form.sslEnabled}
          onChange={(e) => onChange({ sslEnabled: e.target.checked })}
        />
        <span className="font-medium">Use SSL</span>
      </label>
    )
  }
  return (
    <label className="space-y-1">
      <span className="font-medium">SSL mode</span>
      <select aria-label="SSL mode" value={form.sslMode} onChange={(e) => onChange({ sslMode: e.target.value })} className={INPUT_CLASS}>
        {PG_SSL_MODES.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
      </select>
    </label>
  )
}

function InlineDbFields({
  form,
  onChange,
  onDialectChange,
}: {
  readonly form: DbFormState
  readonly onChange: (patch: Partial<DbFormState>) => void
  readonly onDialectChange: (next: DatabaseDialect) => void
}) {
  return (
    <div className="grid gap-2 sm:grid-cols-2">
      <label className="space-y-1">
        <span className="font-medium">Database kind</span>
        <select aria-label="New credential database kind" value={form.dialect} onChange={(e) => onDialectChange(e.target.value as DatabaseDialect)} className={INPUT_CLASS}>
          <option value="postgresql">PostgreSQL</option>
          <option value="mysql">MySQL</option>
        </select>
      </label>
      <TextField label="Credential name" ariaLabel="New credential name" value={form.name} onChange={(name) => onChange({ name })} placeholder={form.dialect === 'mysql' ? 'e.g. Prod MySQL' : 'e.g. Prod PostgreSQL'} />
      <TextField label="Host" ariaLabel="Database host" value={form.host} onChange={(host) => onChange({ host })} placeholder="db.example.com" />
      <TextField label="Port" ariaLabel="Database port" type="number" value={form.port} onChange={(port) => onChange({ port })} />
      <TextField label="Database" ariaLabel="Database name" value={form.database} onChange={(database) => onChange({ database })} placeholder="analytics" />
      <TextField label="User" ariaLabel="Database user" value={form.user} onChange={(user) => onChange({ user })} placeholder="readonly" />
      <TextField label="Password" ariaLabel="Database password" type="password" value={form.password} onChange={(password) => onChange({ password })} />
      <SslField form={form} onChange={onChange} />
    </div>
  )
}

export function InlineCreateDbCredential({
  defaultDialect,
  defaultName,
  onCreated,
  onCancel,
}: InlineCreateDbCredentialProps) {
  const [form, setForm] = useState<DbFormState>({
    dialect: defaultDialect,
    name: defaultName ? `${defaultName} Credential` : '',
    host: 'localhost',
    port: defaultPortFor(defaultDialect),
    database: '',
    user: '',
    password: '',
    sslMode: 'prefer',
    sslEnabled: false,
  })
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const activeRef = useRef(true)
  useEffect(() => {
    activeRef.current = true
    return () => { activeRef.current = false }
  }, [])
  const { create } = useCredentialRequests()

  const patchForm = (patch: Partial<DbFormState>) => setForm((prev) => ({ ...prev, ...patch }))
  const handleDialectChange = (next: DatabaseDialect) => {
    setForm((prev) => ({
      ...prev,
      dialect: next,
      port: !prev.port.trim() || prev.port.trim() === defaultPortFor(prev.dialect) ? defaultPortFor(next) : prev.port,
    }))
  }

  const handleSave = async () => {
    const validationError = validateDbForm(form)
    if (validationError) { setError(validationError); return }
    setError(null)
    setSaving(true)
    try {
      const created = await createDbCredentialFromForm(form, create)
      if (activeRef.current) onCreated(created)
    } catch (err) {
      if (activeRef.current) setError(errorReason(err, 'Could not create database credential.'))
    } finally {
      if (activeRef.current) setSaving(false)
    }
  }

  return (
    <div className="space-y-3 rounded-md border border-border bg-muted/30 p-3 text-xs" data-testid="inline-create-db-credential">
      <div className="flex items-center justify-between">
        <span className="font-semibold text-foreground">New database credential</span>
        <button type="button" onClick={onCancel} disabled={saving} className="text-muted-foreground hover:text-foreground disabled:opacity-50">Cancel</button>
      </div>
      {error && <p role="alert" className="m-0 text-destructive">{error}</p>}
      <InlineDbFields form={form} onChange={patchForm} onDialectChange={handleDialectChange} />
      <div className="flex justify-end gap-2">
        <Button type="button" variant="outline" size="sm" onClick={onCancel} disabled={saving}>Cancel</Button>
        <Button type="button" size="sm" onClick={handleSave} disabled={saving}>
          {saving ? (<><Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden />Saving…</>) : (
            'Save credential'
          )}
        </Button>
      </div>
    </div>
  )
}
