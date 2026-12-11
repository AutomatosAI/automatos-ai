/**
 * PRD-288 §11.3 and §11.6 — the module records and page answers, checked where they enter the browser.
 *
 * Each reader answers the value in its own shape, or null for anything else (a type's, a field's and an
 * action's name held to §11.1's grammar, as the server holds them); the API client turns a null
 * into one plain sentence (./requests.ts). A page's document is one A2UI `createSurface` message on core's
 * catalogue (PRD-300 §5.1), read by the dashboards' message parser (lib/dashboards/parse-page.ts): a page answer
 * whose document is not one, names another catalogue, or holds data or feeds (a dashboard's, never a module page's),
 * is null whole. The renderer checks each component
 * against the catalogue when it draws.
 */
import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'
import { FEEDS_EXTENSION } from '@/lib/a2ui/limits'
import { parsePageMessage } from '@/lib/dashboards/parse-page'
import type { PageMessage } from '@/lib/dashboards/types'

import {
  type Fields,
  hasOnlyKeys,
  isBoolean,
  isFiniteNumber,
  isNonEmptyString,
  isRecord,
  isString,
  isStringOrNull,
  parseAll,
} from './guards'
import { isName } from './record-parts'
import {
  type ActionSetValue,
  type FieldType,
  type FieldValue,
  type MakerBy,
  type MakerValue,
  type ModulePageAnswer,
  type ModuleRecord,
  type PageChange,
  type PageComparison,
  type RecordActionView,
  type RecordField,
  type RecordTypeView,
  type RecordsAnswer,
  type RecordsExportPage,
  type RecordsPage,
  type RoomValue,
  type WaitingVersion,
} from './types'

const FIELD_TYPES: ReadonlySet<unknown> = new Set<FieldType>([
  'text', 'long_text', 'number', 'boolean', 'date', 'datetime', 'choice', 'record', 'maker', 'room',
])
const WRITTEN_BY_MODULE = 'module'
const MAKER_BY: ReadonlySet<unknown> = new Set<MakerBy>(['person', 'agent', 'module'])
const MAKER_KEYS: ReadonlySet<string> = new Set(['by', 'person', 'agent', 'module', 'names'])
const MAKER_NAME_KEYS: ReadonlySet<string> = new Set(['person', 'agent'])
const ROOM_KEYS: ReadonlySet<string> = new Set(['member', 'title'])
const SOURCES: ReadonlySet<unknown> = new Set(['default', 'workspace'])
const CHANGES: ReadonlySet<unknown> = new Set(['added', 'removed', 'changed'])

function parseStrings(value: unknown): readonly string[] | null {
  return parseAll(value, (item) => (isString(item) ? item : null))
}

/** A field as the server serves it; a field with no label of its own shows its name (§11.1). */
export function parseRecordField(value: unknown): RecordField | null {
  if (!isRecord(value) || !isName(value.name) || !FIELD_TYPES.has(value.type)) return null
  const choices = value.choices === undefined || value.choices === null ? [] : parseStrings(value.choices)
  const of = value.of === undefined ? null : value.of
  if (choices === null || !(of === null || isName(of))) return null
  if (!isBoolean(value.required ?? false) || !isBoolean(value.sensitive ?? false)) return null
  const writtenBy = value.written_by ?? null
  if (writtenBy !== null && writtenBy !== WRITTEN_BY_MODULE) return null
  return Object.freeze({
    name: value.name,
    label: isNonEmptyString(value.label) ? value.label : value.name,
    type: value.type as FieldType,
    required: value.required === true,
    sensitive: value.sensitive === true,
    choices,
    of,
    ...(writtenBy === WRITTEN_BY_MODULE ? { written_by: WRITTEN_BY_MODULE } : {}),
  })
}

function hasTypeFlags(value: Fields): boolean {
  return isBoolean(value.evidence) && isBoolean(value.can_read) && isBoolean(value.can_change)
    && (value.count === null || isFiniteNumber(value.count))
}

function parseTypeView(value: unknown): RecordTypeView | null {
  if (!isRecord(value) || !isName(value.name) || !isName(value.title) || !hasTypeFlags(value)) return null
  const fields = parseAll(value.fields, parseRecordField)
  if (fields === null) return null
  return Object.freeze({
    name: value.name,
    label: isNonEmptyString(value.label) ? value.label : value.name,
    title: value.title,
    evidence: value.evidence as boolean,
    fields,
    can_read: value.can_read as boolean,
    can_change: value.can_change as boolean,
    count: value.count as number | null,
  })
}

function isActionSetValue(value: unknown): value is ActionSetValue {
  return value === null || isString(value) || isBoolean(value) || isFiniteNumber(value)
}

function parseActionSet(value: unknown): Readonly<Record<string, ActionSetValue>> | null | undefined {
  if (value === undefined) return undefined
  if (!isRecord(value) || !Object.values(value).every(isActionSetValue)) return null
  return Object.freeze({ ...(value as Record<string, ActionSetValue>) })
}

function parseActionView(value: unknown): RecordActionView | null {
  if (!isRecord(value) || !isName(value.name) || !isName(value.type)) return null
  const confirm = value.confirm === undefined ? null : value.confirm
  const set = parseActionSet(value.set)
  if (!isStringOrNull(confirm) || !isBoolean(value.can_run) || set === null) return null
  const label = isNonEmptyString(value.label) ? value.label : value.name
  return Object.freeze({
    name: value.name,
    label,
    type: value.type,
    ...(set !== undefined ? { set } : {}),
    confirm,
    can_run: value.can_run,
  })
}

/** `GET /records`. */
export function parseRecordsAnswer(value: unknown): RecordsAnswer | null {
  if (!isRecord(value) || !isString(value.module) || !isBoolean(value.writable)) return null
  if (!isStringOrNull(value.reason ?? null) || !isStringOrNull(value.exported_at ?? null)) return null
  const types = parseAll(value.types, parseTypeView)
  const actions = parseAll(value.actions, parseActionView)
  if (types === null || actions === null) return null
  return Object.freeze({
    module: value.module,
    types,
    actions,
    writable: value.writable,
    reason: (value.reason ?? null) as string | null,
    exported_at: (value.exported_at ?? null) as string | null,
  })
}

function isIdOrNull(value: unknown): boolean {
  return value === null || isFiniteNumber(value)
}

function isMakerNames(value: unknown): boolean {
  return value === undefined || (isRecord(value) && hasOnlyKeys(value, MAKER_NAME_KEYS)
    && isStringOrNull(value.person ?? null) && isStringOrNull(value.agent ?? null))
}

/** A `maker` field's value (PRD-290 US-204): who made the record, with the names the server resolved. */
export function isMakerValue(value: unknown): value is MakerValue {
  return isRecord(value) && hasOnlyKeys(value, MAKER_KEYS) && MAKER_BY.has(value.by)
    && isIdOrNull(value.person) && isIdOrNull(value.agent) && isStringOrNull(value.module) && isMakerNames(value.names)
}

/** A `room` field's value (PRD-297 US-103): membership flag and title (or null for non-members). */
export function isRoomValue(value: unknown): value is RoomValue {
  return isRecord(value) && hasOnlyKeys(value, ROOM_KEYS) && isBoolean(value.member)
    && isStringOrNull(value.title ?? null)
}

function isFieldValue(value: unknown): value is FieldValue {
  return value === null || isString(value) || isBoolean(value) || isFiniteNumber(value)
    || isMakerValue(value) || isRoomValue(value)
}

function parseData(value: unknown): Readonly<Record<string, FieldValue>> | null {
  if (!isRecord(value) || !Object.values(value).every(isFieldValue)) return null
  return Object.freeze({ ...(value as Record<string, FieldValue>) })
}

/** One record. */
export function parseRecord(value: unknown): ModuleRecord | null {
  if (!isRecord(value) || !isNonEmptyString(value.id) || !isString(value.type)) return null
  if (!isString(value.created_at) || !isString(value.updated_at)) return null
  const data = parseData(value.data)
  const withheld = value.withheld === undefined ? [] : parseStrings(value.withheld)
  if (data === null || withheld === null) return null
  return Object.freeze({
    id: value.id,
    type: value.type,
    data,
    withheld,
    created_at: value.created_at,
    updated_at: value.updated_at,
  })
}

/** A page of records. */
export function parseRecordsPage(value: unknown): RecordsPage | null {
  if (!isRecord(value) || !isStringOrNull(value.next_cursor ?? null)) return null
  const records = parseAll(value.records, parseRecord)
  if (records === null) return null
  return Object.freeze({ records, next_cursor: (value.next_cursor ?? null) as string | null })
}

/** `{count}`. */
export function parseCount(value: unknown): number | null {
  return isRecord(value) && isFiniteNumber(value.count) ? value.count : null
}

/** `{deleted, kept}` from deleting a module's records. */
export function parseDeleted(value: unknown): { deleted: number; kept: number } | null {
  if (!isRecord(value) || !isFiniteNumber(value.deleted) || !isFiniteNumber(value.kept)) return null
  return { deleted: value.deleted, kept: value.kept }
}

function parseWaiting(value: unknown): WaitingVersion | null | undefined {
  if (value === null || value === undefined) return null
  if (!isRecord(value) || !isNonEmptyString(value.version) || !isBoolean(value.by_you)) return undefined
  const note = value.note ?? null
  if (!isString(value.created_at) || !isStringOrNull(note)) return undefined
  return Object.freeze({ version: value.version, by_you: value.by_you, created_at: value.created_at, note })
}

/** A module page's message: the dashboards' reader, then neither data nor feeds, which a module's page never holds. */
function parseModulePageMessage(value: unknown): PageMessage | null {
  const message = parsePageMessage(value)
  if (message === null || message.createSurface.dataModel !== undefined) return null
  const extensions = message.createSurface.metadata?.extensions
  return isRecord(extensions) && extensions[FEEDS_EXTENSION] !== undefined ? null : message
}

function parsePageRef(value: unknown): ModulePageAnswer['page'] | null {
  if (!isRecord(value) || !isNonEmptyString(value.id) || !isString(value.path)) return null
  if (!isString(value.label) || !isString(value.href)) return null
  return Object.freeze({ id: value.id, path: value.path, label: value.label, href: value.href })
}

function hasPageFlags(value: Fields): boolean {
  return isBoolean(value.locked) && isBoolean(value.can_change) && isBoolean(value.needs_approval)
    && isBoolean(value.newer_default) && isString(value.default_digest) && isStringOrNull(value.stale ?? null)
}

/** `GET /pages/{page_id}` and every write's answer: null whole when anything in it, its document above all, is off its shape. */
export function parsePageAnswer(value: unknown): ModulePageAnswer | null {
  if (!isRecord(value) || !isString(value.module) || value.catalogue !== PAGES_CATALOG_ID) return null
  if (!SOURCES.has(value.source) || !hasPageFlags(value)) return null
  const page = parsePageRef(value.page)
  const document = parseModulePageMessage(value.document)
  const waiting = parseWaiting(value.waiting)
  if (page === null || document === null || waiting === undefined) return null
  return Object.freeze({
    module: value.module,
    page,
    document,
    source: value.source as ModulePageAnswer['source'],
    locked: value.locked as boolean,
    can_change: value.can_change as boolean,
    needs_approval: value.needs_approval as boolean,
    default_digest: value.default_digest as string,
    newer_default: value.newer_default as boolean,
    stale: (value.stale ?? null) as string | null,
    waiting,
    catalogue: PAGES_CATALOG_ID,
  })
}

function parseChange(value: unknown): PageChange | null {
  if (!isRecord(value) || !isNonEmptyString(value.component) || !CHANGES.has(value.change)) return null
  const props = parseStrings(value.props)
  return props === null ? null : Object.freeze({ component: value.component, change: value.change as PageChange['change'], props })
}

function parseSide(value: unknown): { readonly name: string; readonly document: PageMessage } | null {
  if (!isRecord(value) || !isString(value.name)) return null
  const document = parseModulePageMessage(value.document)
  return document === null ? null : Object.freeze({ name: value.name, document })
}

/** `GET …/compare`. */
export function parseComparison(value: unknown): PageComparison | null {
  if (!isRecord(value)) return null
  const left = parseSide(value.left)
  const right = parseSide(value.right)
  const changes = parseAll(value.changes, parseChange)
  if (left === null || right === null || changes === null) return null
  return Object.freeze({ left, right, changes })
}

function parseExportRecords(value: unknown): RecordsExportPage['records'] | null {
  if (!isRecord(value)) return null
  const entries = Object.entries(value).map(([type, records]) => [type, parseAll(records, parseRecord)] as const)
  if (entries.some(([, records]) => records === null)) return null
  return Object.freeze(Object.fromEntries(entries) as Record<string, readonly ModuleRecord[]>)
}

/** `POST /records-export`: one page of at most 500 records. */
export function parseExportPage(value: unknown): RecordsExportPage | null {
  if (!isRecord(value) || !isString(value.module) || !isString(value.version) || !isString(value.exported_at)) return null
  if (!Array.isArray(value.types) || !isStringOrNull(value.next_cursor ?? null)) return null
  const records = parseExportRecords(value.records)
  if (records === null) return null
  return Object.freeze({
    module: value.module,
    version: value.version,
    exported_at: value.exported_at,
    types: Object.freeze([...value.types]),
    records,
    next_cursor: (value.next_cursor ?? null) as string | null,
  })
}
