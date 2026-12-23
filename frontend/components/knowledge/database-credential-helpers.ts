/**
 * PRD-318 US-203 — pure helpers for AddDatabaseModal:
 *  - PostgreSQL and MySQL credentials only (never Redis, MongoDB, or unrelated "db" names).
 *  - Database dialect follows the chosen credential's type.
 *  - Always shows the credential type's display name (never "()").
 *  - Surfaces the server's error reason when creating or testing fails.
 */
import type { Credential } from '@/lib/api/credentials'

export type DatabaseDialect = 'postgresql' | 'mysql'

const POSTGRES_TYPE_NAMES = new Set(['postgres_credentials', 'postgres'])
const MYSQL_TYPE_NAMES = new Set(['mysql_credentials', 'mysql'])

export function dialectForCredential(
  cred: Pick<Credential, 'credential_type_name' | 'credential_type_display_name'>,
): DatabaseDialect | null {
  const typeName = (cred.credential_type_name || '').trim().toLowerCase()
  if (POSTGRES_TYPE_NAMES.has(typeName)) return 'postgresql'
  if (MYSQL_TYPE_NAMES.has(typeName)) return 'mysql'
  return null
}

export function filterDatabaseCredentials(items: readonly Credential[]): Credential[] {
  return items.filter((cred) => dialectForCredential(cred) !== null)
}

export function credentialTypeLabel(
  cred: Pick<Credential, 'credential_type_name' | 'credential_type_display_name'>,
): string {
  const display = (cred.credential_type_display_name || '').trim()
  if (display) return display
  return dialectForCredential(cred) === 'mysql' ? 'MySQL' : 'PostgreSQL'
}

export function errorReason(error: unknown, fallback: string): string {
  if (error && typeof error === 'object') {
    const rec = error as { detail?: unknown; message?: unknown; response?: { data?: { detail?: unknown } } }
    for (const candidate of [rec.response?.data?.detail, rec.detail, rec.message]) {
      if (typeof candidate === 'string' && candidate.trim()) return candidate.trim()
    }
  }
  return fallback
}
