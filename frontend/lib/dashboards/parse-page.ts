/**
 * PRD-300 §5.1, §5.8 and §5.13 (US-209) — the page message, the `/data` message and one feed's state, checked where
 * they enter the browser. A page message is checked only as far as the browser reads it (its envelope, each
 * component's id and name, the feeds block): the library checks the components against the catalogue when it draws.
 * Anything else reads as null, and ./parse.ts refuses the whole answer.
 */
import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'
import { FEEDS_EXTENSION, FEEDS_ROOT } from '@/lib/a2ui/limits'
import {
  type Fields,
  hasOnlyKeys,
  isFiniteNumber,
  isNonEmptyString,
  isRecord,
  isString,
  isStringOrNull,
  parseAll,
} from '@/lib/described-pages/guards'
import type {
  AlertOp,
  AlertSeverity,
  AlertStatus,
  DataMessage,
  FeedDescription,
  FeedSource,
  FeedState,
  FeedStates,
  FeedStatus,
  FeedThresholds,
  PageComponent,
  PageMessage,
  PageSurfaceBody,
} from './types'

const PROTOCOL_VERSION: PageMessage['version'] = '1.0'
const MESSAGE_KEYS: ReadonlySet<string> = new Set(['version', 'createSurface'])
const SURFACE_KEYS: ReadonlySet<string> = new Set(['surfaceId', 'catalogId', 'components', 'dataModel', 'metadata'])
const DATA_MESSAGE_KEYS: ReadonlySet<string> = new Set(['version', 'updateDataModel'])
const FEEDS_PATH = `/${FEEDS_ROOT}`
const FEED_STATUSES: readonly FeedStatus[] = [
  'ok', 'pending', 'partial', 'stale', 'failed', 'not_connected', 'unavailable', 'not_yours',
]

/** A type guard for one of `values`. */
export function oneOf<T extends string>(values: readonly T[]): (value: unknown) => value is T {
  return (value: unknown): value is T => values.some((item) => item === value)
}

export const isFeedStatus = oneOf(FEED_STATUSES)

function isNumberOrNull(value: unknown): value is number | null {
  return value === null || isFiniteNumber(value)
}

function parseComponent(value: unknown): PageComponent | null {
  if (!isRecord(value) || !isNonEmptyString(value.id) || !isNonEmptyString(value.component)) return null
  return Object.freeze({ ...value, id: value.id, component: value.component })
}

function optionalRecord(value: unknown): Fields | undefined | null {
  if (value === undefined) return undefined
  return isRecord(value) ? value : null
}

/** The feeds block, when the metadata has one: it must be an object. */
function feedsBlockReads(metadata: Fields | undefined): boolean {
  if (metadata === undefined || metadata.extensions === undefined) return true
  if (!isRecord(metadata.extensions)) return false
  const feeds = metadata.extensions[FEEDS_EXTENSION]
  return feeds === undefined || isRecord(feeds)
}

function parseSurface(value: unknown): PageSurfaceBody | null {
  if (!isRecord(value) || !hasOnlyKeys(value, SURFACE_KEYS)) return null
  if (!isNonEmptyString(value.surfaceId) || value.catalogId !== PAGES_CATALOG_ID) return null
  const components = parseAll(value.components, parseComponent)
  const dataModel = optionalRecord(value.dataModel)
  const metadata = optionalRecord(value.metadata)
  if (components === null || dataModel === null || metadata === null || !feedsBlockReads(metadata)) return null
  return Object.freeze({
    surfaceId: value.surfaceId,
    catalogId: PAGES_CATALOG_ID,
    components,
    ...(dataModel === undefined ? {} : { dataModel }),
    ...(metadata === undefined ? {} : { metadata }),
  })
}

/** One A2UI 1.0 `createSurface` message on core's catalogue, or null. */
export function parsePageMessage(value: unknown): PageMessage | null {
  if (!isRecord(value) || !hasOnlyKeys(value, MESSAGE_KEYS) || value.version !== PROTOCOL_VERSION) return null
  const createSurface = parseSurface(value.createSurface)
  return createSurface === null ? null : Object.freeze({ version: PROTOCOL_VERSION, createSurface })
}

/** A page message, or null where the answer has none; `undefined` (absent) when the value is not of that shape. */
export function parsePageMessageOrNull(value: unknown): PageMessage | null | undefined {
  if (value === null) return null
  return parsePageMessage(value) ?? undefined
}

const UNCHECKED: FeedSource = Object.freeze({ kind: 'unchecked' })

function parseSource(value: unknown): FeedSource | null {
  if (!isRecord(value)) return null
  if (value.kind === null && value.name === null) return UNCHECKED
  if (!isString(value.name)) return null
  if (value.kind === 'tool' && isString(value.app)) return Object.freeze({ kind: 'tool', app: value.app, name: value.name })
  if (value.kind === 'automatos' && isNonEmptyString(value.read)) {
    return Object.freeze({ kind: 'automatos', read: value.read, name: value.name })
  }
  if (value.kind === 'module' && isNonEmptyString(value.module)) {
    return Object.freeze({ kind: 'module', module: value.module, name: value.name })
  }
  if (value.kind === 'datasource' && isNonEmptyString(value.connection_id)) {
    const engine = value.engine === undefined ? null : value.engine
    if (isStringOrNull(engine)) {
      return Object.freeze({ kind: 'datasource', connection_id: value.connection_id, engine, name: value.name })
    }
  }
  return null
}

function parseDescription(value: unknown): FeedDescription | null {
  if (!isRecord(value) || !isString(value.shows)) return null
  const asks = parseAll(value.asks, (item) => (isString(item) ? item : null))
  return asks === null ? null : Object.freeze({ asks, shows: value.shows })
}

const ALERT_STATUSES: readonly AlertStatus[] = ['ok', 'pending', 'firing', 'resolved']
const ALERT_OPS: readonly AlertOp[] = ['gt', 'gte', 'lt', 'lte']
const ALERT_SEVERITIES: readonly AlertSeverity[] = ['warn', 'critical']
const isAlertStatus = oneOf(ALERT_STATUSES)
const isAlertOp = oneOf(ALERT_OPS)
const isAlertSeverity = oneOf(ALERT_SEVERITIES)

function parseThresholds(value: unknown): FeedThresholds | null | undefined {
  if (value === undefined) return undefined
  if (value === null) return null
  if (!isRecord(value)) return undefined
  const warn = isFiniteNumber(value.warn) ? value.warn : undefined
  const critical = isFiniteNumber(value.critical) ? value.critical : undefined
  if (warn === undefined && critical === undefined) return undefined
  return Object.freeze({
    ...(warn === undefined ? {} : { warn }),
    ...(critical === undefined ? {} : { critical }),
  })
}

/** One feed's state at `/feeds/<key>`, or null. An unknown status refuses it. */
export function parseFeedState(value: unknown): FeedState | null {
  if (!isRecord(value) || !isFeedStatus(value.status)) return null
  if (!isStringOrNull(value.fetched_at) || !isStringOrNull(value.tried_at) || !isStringOrNull(value.error)) return null
  if (!isNumberOrNull(value.every) || !isNumberOrNull(value.took_ms)) return null
  const data = value.data
  if (!(data === null || isRecord(data))) return null
  const source = parseSource(value.source)
  const describe = parseDescription(value.describe)
  if (source === null || describe === null) return null
  const thresholds = parseThresholds(value.thresholds)
  const alertStatus = isAlertStatus(value.alert_status) ? value.alert_status : undefined
  const alertOp = isAlertOp(value.alert_op) ? value.alert_op : undefined
  const alertSeverity = isAlertSeverity(value.alert_severity) ? value.alert_severity : undefined
  return Object.freeze({
    status: value.status,
    source,
    fetched_at: value.fetched_at,
    every: value.every,
    error: value.error,
    data,
    took_ms: value.took_ms,
    tried_at: value.tried_at,
    describe,
    ...(thresholds === undefined ? {} : { thresholds }),
    ...(alertStatus === undefined ? {} : { alert_status: alertStatus }),
    ...(alertOp === undefined ? {} : { alert_op: alertOp }),
    ...(alertSeverity === undefined ? {} : { alert_severity: alertSeverity }),
  })
}

/** No feeds' states: a dashboard with no version shown, or a `/data` answer with no message. */
export const NO_FEEDS: FeedStates = Object.freeze<Record<string, FeedState>>({})

/** Every value of a `{<key>: value}` map read by `parse`, or null when the value is not a map or one is refused. */
export function parseMap<T>(value: unknown, parse: (item: unknown) => T | null): Readonly<Record<string, T>> | null {
  if (!isRecord(value)) return null
  const entries = Object.entries(value)
  const read = entries.flatMap(([key, item]) => {
    const parsed = parse(item)
    return parsed === null ? [] : [[key, parsed] as const]
  })
  return read.length === entries.length ? Object.freeze(Object.fromEntries(read)) : null
}

/** Every feed's state of a `{<key>: state}` map, or null when one is refused. */
export function parseFeedStates(value: unknown): FeedStates | null {
  return parseMap(value, parseFeedState)
}

/** The feeds' states of a read's message: none when its data model has none, null when one is refused. */
export function feedStatesOfMessage(message: PageMessage | undefined): FeedStates | null {
  const feeds = message?.createSurface.dataModel?.[FEEDS_ROOT]
  return feeds === undefined ? NO_FEEDS : parseFeedStates(feeds)
}

/** `/data`'s message, or null. It sets `/feeds` only. */
export function parseDataMessage(value: unknown): DataMessage | null {
  if (!isRecord(value) || !hasOnlyKeys(value, DATA_MESSAGE_KEYS) || value.version !== PROTOCOL_VERSION) return null
  const update = value.updateDataModel
  if (!isRecord(update) || !isNonEmptyString(update.surfaceId) || update.path !== FEEDS_PATH) return null
  if (!isRecord(update.value)) return null
  return Object.freeze({
    version: PROTOCOL_VERSION,
    updateDataModel: Object.freeze({ surfaceId: update.surfaceId, path: FEEDS_PATH, value: update.value }),
  })
}
