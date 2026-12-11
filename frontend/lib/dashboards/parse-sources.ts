/**
 * PRD-300 §5.2, §5.6 and §5.7 (US-209) — what a dashboard can be made of, checked where it enters the browser: the
 * catalogue in words, the sources a feed can read, and one trial run of a feed. Schemas and outlines are kept as
 * served (a screen shows them, nothing reads into them). Null for anything else.
 */
import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'
import {
  isBoolean,
  isFiniteNumber,
  isNonEmptyString,
  isRecord,
  isString,
  isStringOrNull,
  parseAll,
} from '@/lib/described-pages/guards'
import { isFeedStatus, oneOf, parseMap } from './parse-page'
import type {
  AppAction,
  AppSource,
  CatalogueAnswer,
  CatalogueComponent,
  CatalogueProperty,
  FeedTrial,
  ModuleSource,
  ModuleTypeSource,
  NamedReadSource,
  SourcesAnswer,
} from './types'

const isPlacement = oneOf<'any' | 'module'>(['any', 'module'])

function parseStrings(value: unknown): readonly string[] | null {
  return parseAll(value, (item) => (isString(item) ? item : null))
}

function parseProperty(value: unknown): CatalogueProperty | null {
  if (!isRecord(value) || !isNonEmptyString(value.name) || !isBoolean(value.required)) return null
  if (!isBoolean(value.binds) || !isString(value.what)) return null
  return Object.freeze({ name: value.name, required: value.required, binds: value.binds, what: value.what })
}

function parseCatalogueComponent(value: unknown): CatalogueComponent | null {
  if (!isRecord(value) || !isNonEmptyString(value.name) || !isPlacement(value.on) || !isString(value.draws)) return null
  const properties = parseAll(value.properties, parseProperty)
  if (properties === null) return null
  return Object.freeze({ name: value.name, on: value.on, properties, draws: value.draws })
}

/** `GET /api/dashboards/catalogue`: core's catalog document as served, and the same catalogue in words. */
export function parseCatalogue(value: unknown): CatalogueAnswer | null {
  if (!isRecord(value) || !isRecord(value.catalogue) || !isRecord(value.words)) return null
  const words = value.words
  if (words.id !== PAGES_CATALOG_ID || !isString(words.version)) return null
  const rules = parseStrings(words.rules)
  const components = parseAll(words.components, parseCatalogueComponent)
  if (rules === null || components === null) return null
  return Object.freeze({
    catalogue: value.catalogue,
    words: Object.freeze({ id: PAGES_CATALOG_ID, version: words.version, rules, components }),
  })
}

function parseNamedRead(value: unknown): NamedReadSource | null {
  if (!isRecord(value) || !isNonEmptyString(value.read) || !isString(value.label)) return null
  const params = parseMap(value.params, parseStrings)
  if (params === null) return null
  return Object.freeze({ read: value.read, label: value.label, params, outline: value.outline })
}

function parseField(value: unknown): ModuleTypeSource['fields'][number] | null {
  if (!isRecord(value) || !isNonEmptyString(value.name) || !isString(value.label) || !isString(value.type)) return null
  return Object.freeze({ name: value.name, label: value.label, type: value.type })
}

function parseModuleType(value: unknown): ModuleTypeSource | null {
  if (!isRecord(value) || !isNonEmptyString(value.type) || !isString(value.label)) return null
  const fields = parseAll(value.fields, parseField)
  return fields === null ? null : Object.freeze({ type: value.type, label: value.label, fields })
}

function parseModule(value: unknown): ModuleSource | null {
  if (!isRecord(value) || !isNonEmptyString(value.module) || !isString(value.label)) return null
  const types = parseAll(value.types, parseModuleType)
  return types === null ? null : Object.freeze({ module: value.module, label: value.label, types })
}

function parseApp(value: unknown): AppSource | null {
  if (!isRecord(value) || !isNonEmptyString(value.app) || !isString(value.label)) return null
  if (!isFiniteNumber(value.read_actions)) return null
  return Object.freeze({ app: value.app, label: value.label, read_actions: value.read_actions })
}

function parseAction(value: unknown): AppAction | null {
  if (!isRecord(value) || !isNonEmptyString(value.action) || !isString(value.label) || !isString(value.what)) {
    return null
  }
  if (!isRecord(value.input) || !isRecord(value.output)) return null
  return Object.freeze({
    action: value.action,
    label: value.label,
    what: value.what,
    input: value.input,
    output: value.output,
  })
}

function parseAppActions(value: unknown): SourcesAnswer['app'] | undefined {
  if (value === null) return null
  if (!isRecord(value) || !isNonEmptyString(value.app) || !isString(value.label)) return undefined
  const actions = parseAll(value.actions, parseAction)
  return actions === null ? undefined : Object.freeze({ app: value.app, label: value.label, actions })
}

function parseTools(value: unknown): SourcesAnswer['tools'] | null {
  if (!isRecord(value) || !isBoolean(value.available) || !isStringOrNull(value.reason)) return null
  return Object.freeze({ available: value.available, reason: value.reason })
}

/** `GET /api/dashboards/sources[?app=]`: what a feed can read; with `app`, that app's read-only actions. */
export function parseSources(value: unknown): SourcesAnswer | null {
  if (!isRecord(value)) return null
  const automatos = parseAll(value.automatos, parseNamedRead)
  const modules = parseAll(value.modules, parseModule)
  const apps = parseAll(value.apps, parseApp)
  const tools = parseTools(value.tools)
  const app = parseAppActions(value.app ?? null)
  if (automatos === null || modules === null || apps === null || tools === null || app === undefined) return null
  return Object.freeze({ automatos, modules, apps, tools, app })
}

/** `POST /api/dashboards/feeds/try`: one run of a feed, nothing stored. */
export function parseTrial(value: unknown): FeedTrial | null {
  if (!isRecord(value) || !isFeedStatus(value.status) || !isStringOrNull(value.error)) return null
  if (!isFiniteNumber(value.took_ms) || !isBoolean(value.keys_hidden)) return null
  const data = value.data
  if (!(data === null || isRecord(data))) return null
  return Object.freeze({
    status: value.status,
    data,
    outline: value.outline ?? null,
    error: value.error,
    took_ms: value.took_ms,
    keys_hidden: value.keys_hidden,
  })
}
