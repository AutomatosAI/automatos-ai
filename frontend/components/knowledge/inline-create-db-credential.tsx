'use client'

/**
 * PRD-318 US-203.1 — Inline PostgreSQL / MySQL credential creation inside AddDatabaseModal,
 * so an admin can add their first database without leaving the dialog or losing form state.
 * Uses `useCredentialRequests` so step-up confirmation works automatically on hosted/enterprise.
 */
import { useState } from 'react'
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

export function InlineCreateDbCredential({
  defaultDialect,
  defaultName,
  onCreated,
  onCancel,
}: InlineCreateDbCredentialProps) {
  const [dialect, setDialect] = useState<DatabaseDialect>(defaultDialect)
  const [name, setName] = useState(defaultName ? `${defaultName} Credential` : '')
  const [host, setHost] = useState('localhost')
  const [port, setPort] = useState(defaultPortFor(defaultDialect))
  const [database, setDatabase] = useState('')
  const [user, setUser] = useState('')
  const [password, setPassword] = useState('')
  const [sslMode, setSslMode] = useState('prefer')
  const [sslEnabled, setSslEnabled] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { create } = useCredentialRequests()

  const handleDialectChange = (next: DatabaseDialect) => {
    const prevDefault = defaultPortFor(dialect)
    setDialect(next)
    if (!port.trim() || port.trim() === prevDefault) {
      setPort(defaultPortFor(next))
    }
  }

  const handleSave = async () => {
    setError(null)
    const parsedPort = Number(port)
    if (!name.trim()) { setError('Credential name is required.'); return }
    if (!host.trim()) { setError('Host is required.'); return }
    if (!Number.isInteger(parsedPort) || parsedPort < 1 || parsedPort > 65535) {
      setError('Port must be a number between 1 and 65535.')
      return
    }
    if (!database.trim()) { setError('Database name is required.'); return }
    if (!user.trim()) { setError('User is required.'); return }
    if (!password) { setError('Password is required.'); return }

    setSaving(true)
    try {
      const rawTypes = await listCredentialTypes({ active_only: true })
      const types: CredentialType[] = Array.isArray(rawTypes)
        ? rawTypes
        : ((rawTypes as { items?: CredentialType[] })?.items ?? [])
      const credType = findDbCredentialType(types, dialect)
      if (!credType) {
        throw new Error(`No ${dialect === 'mysql' ? 'MySQL' : 'PostgreSQL'} credential type is available.`)
      }

      const credential_data: Record<string, unknown> = {
        host: host.trim(),
        port: parsedPort,
        database: database.trim(),
        user: user.trim(),
        password,
        ...(dialect === 'mysql' ? { ssl_enabled: sslEnabled } : { ssl_mode: sslMode }),
      }

      const created = await create({
        name: name.trim(),
        credential_type_id: credType.id,
        source_kind: 'internal_encrypted',
        credential_data,
      })
      onCreated({
        ...created,
        credential_type_name: created.credential_type_name || credType.name,
        credential_type_display_name: created.credential_type_display_name || credType.display_name,
      })
    } catch (err) {
      setError(errorReason(err, 'Could not create database credential.'))
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="space-y-3 rounded-md border border-border bg-muted/30 p-3 text-xs" data-testid="inline-create-db-credential">
      <div className="flex items-center justify-between">
        <span className="font-semibold text-foreground">New database credential</span>
        <button type="button" onClick={onCancel} disabled={saving} className="text-muted-foreground hover:text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {error && (
        <p role="alert" className="m-0 text-destructive">
          {error}
        </p>
      )}

      <div className="grid gap-2 sm:grid-cols-2">
        <label className="space-y-1">
          <span className="font-medium">Database kind</span>
          <select
            aria-label="New credential database kind"
            value={dialect}
            onChange={(e) => handleDialectChange(e.target.value as DatabaseDialect)}
            className="w-full rounded border border-border bg-background px-2 py-1.5 text-xs"
          >
            <option value="postgresql">PostgreSQL</option>
            <option value="mysql">MySQL</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="font-medium">Credential name</span>
          <input
            type="text"
            aria-label="New credential name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder={dialect === 'mysql' ? 'e.g. Prod MySQL' : 'e.g. Prod PostgreSQL'}
            className="w-full rounded border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>

        <label className="space-y-1">
          <span className="font-medium">Host</span>
          <input
            type="text"
            aria-label="Database host"
            value={host}
            onChange={(e) => setHost(e.target.value)}
            placeholder="db.example.com"
            className="w-full rounded border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>

        <label className="space-y-1">
          <span className="font-medium">Port</span>
          <input
            type="number"
            aria-label="Database port"
            value={port}
            onChange={(e) => setPort(e.target.value)}
            className="w-full rounded border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>

        <label className="space-y-1">
          <span className="font-medium">Database</span>
          <input
            type="text"
            aria-label="Database name"
            value={database}
            onChange={(e) => setDatabase(e.target.value)}
            placeholder="analytics"
            className="w-full rounded border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>

        <label className="space-y-1">
          <span className="font-medium">User</span>
          <input
            type="text"
            aria-label="Database user"
            value={user}
            onChange={(e) => setUser(e.target.value)}
            placeholder="readonly"
            className="w-full rounded border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>

        <label className="space-y-1">
          <span className="font-medium">Password</span>
          <input
            type="password"
            aria-label="Database password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full rounded border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>

        {dialect === 'postgresql' ? (
          <label className="space-y-1">
            <span className="font-medium">SSL mode</span>
            <select
              aria-label="SSL mode"
              value={sslMode}
              onChange={(e) => setSslMode(e.target.value)}
              className="w-full rounded border border-border bg-background px-2 py-1.5 text-xs"
            >
              {PG_SSL_MODES.map((m) => (
                <option key={m.value} value={m.value}>{m.label}</option>
              ))}
            </select>
          </label>
        ) : (
          <label className="flex items-center gap-2 self-end pb-1.5">
            <input
              type="checkbox"
              aria-label="Require SSL"
              checked={sslEnabled}
              onChange={(e) => setSslEnabled(e.target.checked)}
            />
            <span className="font-medium">Use SSL</span>
          </label>
        )}
      </div>

      <div className="flex justify-end gap-2">
        <Button type="button" variant="outline" size="sm" onClick={onCancel} disabled={saving}>
          Cancel
        </Button>
        <Button type="button" size="sm" onClick={handleSave} disabled={saving}>
          {saving ? (
            <>
              <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden />
              Saving…
            </>
          ) : (
            'Save credential'
          )}
        </Button>
      </div>
    </div>
  )
}
