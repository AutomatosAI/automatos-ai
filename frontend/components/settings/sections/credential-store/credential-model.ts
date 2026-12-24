/**
 * PRD-293 US-407 — what the section knows about a stored credential, as pure functions: the row as the list
 * read carries it, which fields of a type are secret, which are shown, the state in words.
 */
import type { Credential, CredentialFieldDefinition } from '@/lib/api/credentials'

import { EXPIRED_WORD, TEST_WORDS } from './copy'

/** What uses a credential, where the read says (populated server-side under PRD-309). */
export interface CredentialUse {
  readonly kind?: string
  readonly id?: string
  readonly name: string
  readonly href?: string | null
}

/** One entry of the list read, plus the facts a later server answer may add. */
export type CredentialRow = Omit<Credential, 'used_by'> & {
  readonly used_by?: readonly CredentialUse[]
  readonly created_by_name?: string | null
}

/** `GET /api/credentials/{id}` also answers the stored values; the section reads them once and drops the secrets. */
export type CredentialWithData = Credential & { readonly credential_data?: Record<string, unknown> }

/**
 * A field as the type list answers it. A type stored as a JSON schema is answered as a field list that keeps the
 * property's own keys, so its `format` is there too.
 */
type MarkedField = CredentialFieldDefinition & { readonly format?: unknown }

/**
 * A field the type list marks as a password in any of its ways is a secret: `type: 'password'`,
 * `format: 'password'` or `typeOptions.password`. Its value is never read into the screen, its box is masked, and
 * it is saved on its own.
 */
export function isSecretField(field: CredentialFieldDefinition): boolean {
  const marked = field as MarkedField
  return marked.type === 'password' || marked.format === 'password' || Boolean(marked.typeOptions?.password)
}

export function secretFields(fields: readonly CredentialFieldDefinition[]): CredentialFieldDefinition[] {
  return fields.filter(isSecretField)
}

/** The fields a person edits with the section's Save: not secret, not hidden. */
export function plainFields(fields: readonly CredentialFieldDefinition[]): CredentialFieldDefinition[] {
  return fields.filter((field) => !isSecretField(field) && field.type !== 'hidden')
}

/** A field's `displayOptions.show` conditions: shown only when each named field holds one of the values. */
export function isShown(field: CredentialFieldDefinition, values: Readonly<Record<string, unknown>>): boolean {
  const conditions = field.displayOptions?.show as Record<string, unknown[]> | undefined
  if (!conditions) return true
  return Object.entries(conditions).every(([name, allowed]) => Array.isArray(allowed) && allowed.includes(values[name]))
}

function isEmptyValue(value: unknown): boolean {
  return value === undefined || value === null || (typeof value === 'string' && value.trim() === '')
}

/** The shown, required, non-secret fields these values leave empty: a save with one of them is refused. */
export function emptyRequiredFields(
  fields: readonly CredentialFieldDefinition[],
  values: Readonly<Record<string, unknown>>,
): CredentialFieldDefinition[] {
  return plainFields(fields).filter((field) => field.required === true && isShown(field, values) && isEmptyValue(values[field.name]))
}

/**
 * The number fields these edits emptied (undefined) that have no default to go back to. A credential stored here
 * cannot hold one empty: the server keeps a value it is not sent and refuses null for a number.
 */
export function emptiedWithNoDefault(
  fields: readonly CredentialFieldDefinition[],
  edits: Readonly<Record<string, unknown>>,
): CredentialFieldDefinition[] {
  return plainFields(fields).filter((field) => field.name in edits && edits[field.name] === undefined && isEmptyValue(field.default))
}

/**
 * The values to send: a field that was emptied (undefined) goes as its type's default. The server keeps a stored
 * value it is not sent, so leaving the field out would keep the old one; with no default it is sent as null, which
 * the settings of an external secret source keep as empty.
 */
export function withEmptiedAsDefault(
  fields: readonly CredentialFieldDefinition[],
  values: Readonly<Record<string, unknown>>,
): Record<string, unknown> {
  const defaults = new Map<string, unknown>(fields.map((field) => [field.name, field.default]))
  return Object.fromEntries(Object.entries(values).map(([name, value]) => [name, value === undefined ? defaults.get(name) ?? null : value]))
}

/** The names of secret fields that hold a value, read once and kept as names only. */
export function setSecretNames(
  fields: readonly CredentialFieldDefinition[],
  data: Readonly<Record<string, unknown>>,
): string[] {
  return secretFields(fields)
    .map((field) => field.name)
    .filter((name) => typeof data[name] === 'string' && (data[name] as string) !== '')
}

/** The values of the non-secret fields only: a secret's value is dropped here and goes no further. */
export function plainValues(
  fields: readonly CredentialFieldDefinition[],
  data: Readonly<Record<string, unknown>>,
): Record<string, unknown> {
  const plain = new Set(plainFields(fields).map((field) => field.name))
  return Object.fromEntries(Object.entries(data).filter(([name]) => plain.has(name)))
}

/** The rows whose name or description holds the search text, in the environment chosen ('' for all). */
export function filterRows(rows: readonly CredentialRow[], search: string, environment: string): CredentialRow[] {
  const needle = search.trim().toLowerCase()
  return rows.filter((row) => {
    if (environment !== '' && row.environment !== environment) return false
    return needle === '' || `${row.name} ${row.description ?? ''}`.toLowerCase().includes(needle)
  })
}

export function tagsOf(text: string): string[] {
  return text.split(',').map((tag) => tag.trim()).filter((tag) => tag !== '')
}

export function isExpired(row: Pick<Credential, 'expires_at'>, now: number = Date.now()): boolean {
  return row.expires_at !== null && new Date(row.expires_at).getTime() < now
}

export interface CredentialState {
  readonly word: string
  readonly tone: 'good' | 'bad' | 'quiet'
}

/** The state in words: expired first, then the last test's result. */
export function stateOf(row: Pick<Credential, 'expires_at' | 'test_status'>, now: number = Date.now()): CredentialState {
  if (isExpired(row, now) || row.test_status === 'expired') return { word: EXPIRED_WORD, tone: 'bad' }
  const status = row.test_status ?? 'not_tested'
  const word = TEST_WORDS[status] ?? TEST_WORDS.not_tested
  if (status === 'passed') return { word, tone: 'good' }
  return { word, tone: status === 'failed' ? 'bad' : 'quiet' }
}
