/**
 * PRD-300 §5.1, §5.2 and §5.12 (US-221): what the browser reads of a module's page message besides what the
 * renderer draws: a record component's properties as the editor changes them, a Button's action, the event a Button
 * raised (one of four names, or nothing the host acts on), and the page's lock in the surface's extensions.
 *
 * The server checked the message against the module and core's catalogue, and the library checks it again when it
 * draws: these readers narrow a part to its type and refuse (null) anything off it, so nothing unread is cast. Pure.
 */
import type { PageAction } from '@/lib/a2ui/page-action'
import {
  BUTTON_EVENTS,
  FILTERS_MAX,
  LIST_COLUMNS,
  LOCKED_KEY,
  PAGE_EXTENSION,
  PAGE_ID_PATTERN,
  RECORD_FIELDS,
  TILES,
  type ButtonEventName,
} from '@/lib/a2ui/limits'
import type { PageComponent as MessagePart, PageMessage } from '@/lib/dashboards/types'

import { type Fields, hasOnlyKeys, isBoolean, isFiniteNumber, isNonEmptyString, isRecord, isString, parseAll } from './guards'
import type { ButtonAction, ButtonEvent, ComponentOf, ComponentName, PageComponent, SortBy, TileSpec, Where } from './types'

/** A record type's, a field's and an action's name (§11.1). */
export const NAME_GRAMMAR = /^[a-z][a-z0-9_]{0,31}$/

const SORT_ORDERS: ReadonlySet<unknown> = new Set(['asc', 'desc'])
const TILE_KEYS: ReadonlySet<string> = new Set(['label', 'type', 'where'])
const SORT_KEYS: ReadonlySet<string> = new Set(['by', 'order'])
const EVENT_KEYS: ReadonlySet<string> = new Set(['name', 'context'])

/** A type's, a field's or an action's name. */
export function isName(value: unknown): value is string {
  return isString(value) && NAME_GRAMMAR.test(value)
}

/** A page of the module, by the id its manifest gives it. */
export function isPageId(value: unknown): value is string {
  return isString(value) && PAGE_ID_PATTERN.test(value)
}

function absentOr(value: unknown, check: (item: unknown) => boolean): boolean {
  return value === undefined || check(value)
}

/** A list's filters: none to six. */
const FILTERS = { min: 0, max: FILTERS_MAX } as const

/** A count the catalogue allows: `min` to `max` items. */
interface Count {
  readonly min: number
  readonly max: number
}

/** True when a list holds `range.min` to `range.max` items. */
function fits<T>(items: readonly T[] | null, range: Count): items is readonly T[] {
  return items !== null && items.length >= range.min && items.length <= range.max
}

/** A list of names of the count `range` allows, or null. */
function names(value: unknown, range: Count): readonly string[] | null {
  const parsed = parseAll(value, (item) => (isName(item) ? item : null))
  return fits(parsed, range) ? parsed : null
}

function isWhere(value: unknown): value is Where {
  return isRecord(value)
    && Object.entries(value).every(([key, item]) => isName(key) && (isString(item) || isBoolean(item) || isFiniteNumber(item)))
}

function isSort(value: unknown): value is SortBy {
  return isRecord(value) && hasOnlyKeys(value, SORT_KEYS) && isName(value.by) && SORT_ORDERS.has(value.order)
}

function tileOf(value: unknown): TileSpec | null {
  // a label may be empty while a manager writes it; the editor will not save it so (page-edits.ts hasEmptyText)
  if (!isRecord(value) || !hasOnlyKeys(value, TILE_KEYS) || !isString(value.label) || !isName(value.type)) return null
  if (value.where === undefined) return { label: value.label, type: value.type }
  return isWhere(value.where) ? { label: value.label, type: value.type, where: value.where } : null
}

/** True when every optional property the list has fits it. */
function listOptionsFit(part: MessagePart): boolean {
  return absentOr(part.filters, (value) => names(value, FILTERS) !== null) && absentOr(part.where, isWhere)
    && absentOr(part.of, isName) && absentOr(part.sort, isSort) && absentOr(part.open, isPageId) && absentOr(part.create, isPageId)
}

function listOf(part: MessagePart): ComponentOf<'RecordList'> | null {
  const columns = names(part.columns, LIST_COLUMNS)
  const filters = names(part.filters, FILTERS)
  if (!isName(part.type) || columns === null || !listOptionsFit(part)) return null
  return {
    id: part.id,
    component: 'RecordList',
    type: part.type,
    columns,
    ...(filters === null ? {} : { filters }),
    ...(isWhere(part.where) ? { where: part.where } : {}),
    ...(isName(part.of) ? { of: part.of } : {}),
    ...(isSort(part.sort) ? { sort: part.sort } : {}),
    ...(isPageId(part.open) ? { open: part.open } : {}),
    ...(isPageId(part.create) ? { create: part.create } : {}),
  }
}

function tilesOf(part: MessagePart): ComponentOf<'Tiles'> | null {
  const tiles = parseAll(part.tiles, tileOf)
  return !fits(tiles, TILES) ? null : { id: part.id, component: 'Tiles', tiles }
}

function recordOf(part: MessagePart): ComponentOf<'Record'> | null {
  const fields = names(part.fields, RECORD_FIELDS)
  return isName(part.type) && fields !== null ? { id: part.id, component: 'Record', type: part.type, fields } : null
}

function formOf(part: MessagePart): ComponentOf<'RecordForm'> | null {
  const fields = names(part.fields, RECORD_FIELDS)
  if (!isName(part.type) || fields === null || !absentOr(part.then, isPageId)) return null
  const then = isString(part.then) ? { then: part.then } : {}
  return { id: part.id, component: 'RecordForm', type: part.type, fields, ...then }
}

function timelineOf(part: MessagePart): ComponentOf<'Timeline'> | null {
  if (!isName(part.type) || !isName(part.at) || !isName(part.title)) return null
  if (!absentOr(part.body, isName) || !absentOr(part.of, isName)) return null
  return {
    id: part.id,
    component: 'Timeline',
    type: part.type,
    at: part.at,
    title: part.title,
    ...(isName(part.body) ? { body: part.body } : {}),
    ...(isName(part.of) ? { of: part.of } : {}),
  }
}

function buttonOf(part: MessagePart): ComponentOf<'Button'> | null {
  const action = buttonActionOf(part.action)
  return isNonEmptyString(part.label) && action !== null ? { id: part.id, component: 'Button', label: part.label, action } : null
}

const READERS: Readonly<Record<ComponentName, (part: MessagePart) => PageComponent | null>> = {
  Tiles: tilesOf,
  RecordList: listOf,
  Record: recordOf,
  RecordForm: formOf,
  Timeline: timelineOf,
  Button: buttonOf,
}

function isRecordName(value: string): value is ComponentName {
  return Object.prototype.hasOwnProperty.call(READERS, value)
}

/** A part of the message as one of the six record components, or null for any other part or one off its shape. */
export function recordPartOf(part: MessagePart): PageComponent | null {
  return isRecordName(part.component) ? READERS[part.component](part) : null
}

function isEventName(value: unknown): value is ButtonEventName {
  return isString(value) && Object.prototype.hasOwnProperty.call(BUTTON_EVENTS, value)
}

/** The value an event's context carries under its one name, when it fits that name. */
function carried(name: ButtonEventName, context: unknown): string | null {
  const key = BUTTON_EVENTS[name]
  if (!isRecord(context) || Object.keys(context).length !== 1) return null
  const value = context[key]
  const fits = name === 'open_page' ? isPageId(value) : isName(value)
  return fits && isString(value) ? value : null
}

/** A Button's `action` as the message holds it: one of the four events with its one name, or null. */
export function buttonActionOf(value: unknown): ButtonAction | null {
  if (!isRecord(value) || Object.keys(value).length !== 1 || !isRecord(value.event)) return null
  const event = value.event
  if (!hasOnlyKeys(event, EVENT_KEYS) || !isEventName(event.name)) return null
  const named = carried(event.name, event.context)
  return named === null ? null : actionWith(event.name, named)
}

/** The action of the event `name` carrying `value` under its one name. */
function actionWith(name: ButtonEventName, value: string): ButtonAction {
  switch (name) {
    case 'record_action':
      return { event: { name, context: { action: value } } }
    case 'open_page':
      return { event: { name, context: { page: value } } }
    case 'open_room':
      return { event: { name, context: { field: value } } }
    case 'open_ticket':
      return { event: { name, context: { field: value } } }
  }
}

/** The event a Button raised, as the host acts on it; null for a name off the closed list or a context off its shape. */
export function buttonEventOf(action: PageAction): ButtonEvent | null {
  if (!isEventName(action.name)) return null
  const value = carried(action.name, action.context)
  return value === null ? null : { name: action.name, value, buttonId: action.sourceComponentId }
}

/** The page's own extension (`app_automatos_page`), or an empty one. */
function pageExtensionOf(message: PageMessage): Fields {
  const extensions = message.createSurface.metadata?.extensions
  const page = isRecord(extensions) ? extensions[PAGE_EXTENSION] : undefined
  return isRecord(page) ? page : {}
}

/** What the page says of its lock: true or false when it says, undefined when it says nothing. */
export function lockedOf(message: PageMessage): boolean | undefined {
  const locked = pageExtensionOf(message)[LOCKED_KEY]
  return isBoolean(locked) ? locked : undefined
}

/** The message without its page extension: a workspace's version never carries the lock (only a module's default may). */
export function withoutLock(message: PageMessage): PageMessage {
  const { metadata, ...surface } = message.createSurface
  if (metadata === undefined) return message
  const extensions = isRecord(metadata.extensions) ? metadata.extensions : undefined
  if (extensions === undefined || !(PAGE_EXTENSION in extensions)) return message
  const { [PAGE_EXTENSION]: _lock, ...keptExtensions } = extensions
  const { extensions: _all, ...keptMetadata } = metadata
  const nextMetadata = Object.keys(keptExtensions).length > 0 ? { ...keptMetadata, extensions: keptExtensions } : keptMetadata
  const withMetadata = Object.keys(nextMetadata).length > 0 ? { metadata: nextMetadata } : {}
  return { ...message, createSurface: { ...surface, ...withMetadata } }
}
