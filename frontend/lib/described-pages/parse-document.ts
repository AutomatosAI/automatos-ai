/**
 * PRD-288 §11.4 (D33) — a page document, checked where it enters the browser.
 *
 * The document is a flat list of components, each with an id and a name from core's catalogue
 * (`automatos-catalogue/v1`), containers naming their children by id, one `root`, and nothing else. A
 * component the catalogue does not have, a key its entry does not list, a missing `root`, a child that is
 * not there, a component that is a child twice or of nothing, a loop, or any value of the wrong shape
 * makes the whole document null: half a page is never drawn (§11.7).
 *
 * The server checked the document against the module's types, fields, actions and pages when it was
 * saved; the browser checks its shape only, and each component says plainly when a name it needs is
 * not in the module's records answer.
 */
import {
  type Fields,
  hasOnlyKeys,
  isBoolean,
  isFiniteNumber,
  isNonEmptyString,
  isRecord,
  isString,
  isText,
  parseAll,
  parseNames,
} from './guards'
import {
  PAGE_FORMAT,
  type ButtonTarget,
  type ComponentName,
  type PageComponent,
  type PageDocument,
  type SortBy,
  type TileSpec,
  type Where,
} from './types'

/** A component's id, and a page's id (`open`, `create`, `then`): the grammar the server holds them to. */
export const COMPONENT_ID_GRAMMAR = /^[a-z][a-z0-9-]{0,31}$/
/** A record type's, a field's and an action's name (§11.1). */
export const NAME_GRAMMAR = /^[a-z][a-z0-9_]{0,31}$/
export const ROOT_ID = 'root'
export const MAX_COMPONENTS = 40

const LIMITS = {
  stack: [1, 20],
  columns: [2, 3],
  heading: [1, 120],
  text: [1, 2000],
  tiles: [1, 8],
  listColumns: [1, 8],
  filters: [0, 6],
  fields: [1, 40],
} as const

const DOCUMENT_KEYS: ReadonlySet<string> = new Set(['format', 'locked', 'components'])
const SORT_KEYS: ReadonlySet<string> = new Set(['by', 'order'])
const TILE_KEYS: ReadonlySet<string> = new Set(['label', 'type', 'where'])
const SORT_ORDERS: ReadonlySet<unknown> = new Set(['asc', 'desc'])

type Reader = (fields: Fields, id: string) => PageComponent | null

interface CatalogueEntry {
  readonly keys: ReadonlySet<string>
  readonly read: Reader
}

function keysOf(...props: string[]): ReadonlySet<string> {
  return new Set(['id', 'component', ...props])
}

/** A type's, a field's or an action's name. */
export function isName(value: unknown): value is string {
  return isString(value) && NAME_GRAMMAR.test(value)
}

/** A component's or a page's id. */
export function isComponentId(value: unknown): value is string {
  return isString(value) && COMPONENT_ID_GRAMMAR.test(value)
}

/** Absent, or present and passing `check`. JSON has no undefined, so a null is a wrong shape. */
function absentOr(value: unknown, check: (item: unknown) => boolean): boolean {
  return value === undefined || check(value)
}

/** `min` to `max` names, each of the names' grammar; null otherwise. */
function parseFieldNames(value: unknown, min: number, max: number): readonly string[] | null {
  const names = parseNames(value, min, max)
  return names !== null && names.every(isName) ? names : null
}

function isWhere(value: unknown): value is Where {
  if (!isRecord(value)) return false
  return Object.entries(value).every(([field, item]) => isName(field) && (isString(item) || isBoolean(item) || isFiniteNumber(item)))
}

function isSort(value: unknown): value is SortBy {
  return isRecord(value) && hasOnlyKeys(value, SORT_KEYS) && isName(value.by) && SORT_ORDERS.has(value.order)
}

function parseTile(value: unknown): TileSpec | null {
  if (!isRecord(value) || !hasOnlyKeys(value, TILE_KEYS)) return null
  if (!isNonEmptyString(value.label) || !isName(value.type) || !absentOr(value.where, isWhere)) return null
  return { label: value.label, type: value.type, ...(value.where === undefined ? {} : { where: value.where as Where }) }
}

/** An optional field or action name. */
function optionalName(value: unknown): boolean {
  return absentOr(value, isName)
}

/** An optional page id. */
function optionalPage(value: unknown): boolean {
  return absentOr(value, isComponentId)
}

/** The present optional keys of `fields`, copied as they are (each already checked). */
function present(fields: Fields, keys: readonly string[]): Fields {
  return Object.fromEntries(keys.filter((key) => fields[key] !== undefined).map((key) => [key, fields[key]]))
}

function container(name: 'Stack' | 'Columns', [min, max]: readonly [number, number]): Reader {
  return (fields, id) => {
    const children = parseNames(fields.children, min, max)
    return children === null ? null : ({ id, component: name, children } as PageComponent)
  }
}

function textual(name: 'Heading' | 'Text', [min, max]: readonly [number, number]): Reader {
  return (fields, id) => (isText(fields.text, min, max) ? ({ id, component: name, text: fields.text } as PageComponent) : null)
}

const readTiles: Reader = (fields, id) => {
  const tiles = parseAll(fields.tiles, parseTile)
  if (tiles === null || tiles.length < LIMITS.tiles[0] || tiles.length > LIMITS.tiles[1]) return null
  return { id, component: 'Tiles', tiles }
}

const readRecordList: Reader = (fields, id) => {
  const columns = parseFieldNames(fields.columns, ...LIMITS.listColumns)
  const filtersOk = absentOr(fields.filters, (value) => parseFieldNames(value, ...LIMITS.filters) !== null)
  const namesOk = optionalName(fields.of) && optionalPage(fields.open) && optionalPage(fields.create)
  if (!isName(fields.type) || columns === null || !filtersOk || !namesOk) return null
  if (!absentOr(fields.where, isWhere) || !absentOr(fields.sort, isSort)) return null
  const optional = present(fields, ['filters', 'where', 'of', 'sort', 'open', 'create'])
  return { id, component: 'RecordList', type: fields.type, columns, ...optional } as PageComponent
}

const readRecord: Reader = (fields, id) => {
  const names = parseFieldNames(fields.fields, ...LIMITS.fields)
  if (!isName(fields.type) || names === null) return null
  return { id, component: 'Record', type: fields.type, fields: names }
}

const readRecordForm: Reader = (fields, id) => {
  const names = parseFieldNames(fields.fields, ...LIMITS.fields)
  if (!isName(fields.type) || names === null || !optionalPage(fields.then)) return null
  return { id, component: 'RecordForm', type: fields.type, fields: names, ...present(fields, ['then']) } as PageComponent
}

const readTimeline: Reader = (fields, id) => {
  const named = [fields.type, fields.at, fields.title].every(isName)
  if (!named || !optionalName(fields.body) || !optionalName(fields.of)) return null
  const { type, at, title } = fields as { type: string; at: string; title: string }
  return { id, component: 'Timeline', type, at, title, ...present(fields, ['body', 'of']) } as PageComponent
}

const TARGET_KINDS: ReadonlySet<string> = new Set(['room', 'ticket'])
const TARGET_KEYS: ReadonlySet<string> = new Set(['field'])

/** PRD-290 §5.6 — `{room: {field}}` or `{ticket: {field}}`: exactly one target, naming a field. */
export function isButtonTarget(value: unknown): value is ButtonTarget {
  if (!isRecord(value)) return false
  const entries = Object.entries(value)
  if (entries.length !== 1) return false
  const [kind, target] = entries[0]
  return TARGET_KINDS.has(kind) && isRecord(target) && hasOnlyKeys(target, TARGET_KEYS) && isName(target.field)
}

/** A button runs an action or opens something (a page, or a room or ticket by a field): exactly one of the two. */
const readButton: Reader = (fields, id) => {
  const hasAction = fields.action !== undefined
  const hasOpen = fields.open !== undefined
  if (!isNonEmptyString(fields.label) || hasAction === hasOpen) return null
  if (!optionalName(fields.action) || !(optionalPage(fields.open) || isButtonTarget(fields.open))) return null
  return { id, component: 'Button', label: fields.label, ...present(fields, ['action', 'open']) } as PageComponent
}

/** Core's catalogue, `automatos-catalogue/v1`: each entry's keys and its reader. */
export const CATALOGUE: Readonly<Record<ComponentName, CatalogueEntry>> = {
  Stack: { keys: keysOf('children'), read: container('Stack', LIMITS.stack) },
  Columns: { keys: keysOf('children'), read: container('Columns', LIMITS.columns) },
  Heading: { keys: keysOf('text'), read: textual('Heading', LIMITS.heading) },
  Text: { keys: keysOf('text'), read: textual('Text', LIMITS.text) },
  Tiles: { keys: keysOf('tiles'), read: readTiles },
  RecordList: { keys: keysOf('type', 'columns', 'filters', 'where', 'of', 'sort', 'open', 'create'), read: readRecordList },
  Record: { keys: keysOf('type', 'fields'), read: readRecord },
  RecordForm: { keys: keysOf('type', 'fields', 'then'), read: readRecordForm },
  Timeline: { keys: keysOf('type', 'at', 'title', 'body', 'of'), read: readTimeline },
  Button: { keys: keysOf('label', 'action', 'open'), read: readButton },
}

function isComponentName(value: unknown): value is ComponentName {
  return isString(value) && Object.prototype.hasOwnProperty.call(CATALOGUE, value)
}

/** One component, or null when its name, its id, its keys or any of its values is off the catalogue. */
export function parsePageComponent(value: unknown): PageComponent | null {
  if (!isRecord(value) || !isComponentName(value.component)) return null
  if (!isComponentId(value.id)) return null
  const entry = CATALOGUE[value.component]
  return hasOnlyKeys(value, entry.keys) ? entry.read(value, value.id) : null
}

/** The ids a container names; none for any other component. */
export function childrenOf(component: PageComponent): readonly string[] {
  return 'children' in component ? component.children : []
}

/** How many containers name each id as a child, or null when one names an id that is not there or `root`. */
function parentCounts(components: readonly PageComponent[], known: ReadonlySet<string>): ReadonlyMap<string, number> | null {
  const named = components.flatMap(childrenOf)
  if (named.some((child) => !known.has(child) || child === ROOT_ID)) return null
  return named.reduce((counts, child) => new Map(counts).set(child, (counts.get(child) ?? 0) + 1), new Map<string, number>())
}

/** How many components a walk down from `root` reaches. */
function reachedFromRoot(byId: ReadonlyMap<string, PageComponent>): number {
  const seen = new Set<string>()
  const waiting = [ROOT_ID]
  while (waiting.length > 0) {
    const id = waiting.pop() as string
    const component = byId.get(id)
    if (seen.has(id) || component === undefined) continue
    seen.add(id)
    waiting.push(...childrenOf(component))
  }
  return seen.size
}

/** One `root`, every other component the child of exactly one container, no loop and nothing left over. */
export function isComponentTree(components: readonly PageComponent[]): boolean {
  const byId = new Map(components.map((component) => [component.id, component]))
  if (byId.size !== components.length || !byId.has(ROOT_ID)) return false
  const counts = parentCounts(components, new Set(byId.keys()))
  if (counts === null) return false
  if (components.some(({ id }) => id !== ROOT_ID && counts.get(id) !== 1)) return false
  return reachedFromRoot(byId) === components.length
}

/** The document, or null for anything that is not an `automatos-page/v1` document this catalogue can draw. */
export function parsePageDocument(value: unknown): PageDocument | null {
  if (!isRecord(value) || !hasOnlyKeys(value, DOCUMENT_KEYS) || value.format !== PAGE_FORMAT) return null
  if (!absentOr(value.locked, isBoolean)) return null
  const components = parseAll(value.components, parsePageComponent)
  if (components === null || components.length > MAX_COMPONENTS || !isComponentTree(components)) return null
  return Object.freeze({
    format: PAGE_FORMAT,
    ...(value.locked === undefined ? {} : { locked: value.locked as boolean }),
    components,
  })
}
