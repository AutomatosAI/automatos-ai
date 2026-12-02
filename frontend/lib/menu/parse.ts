/**
 * PRD-288 §9.4 — the menu document, checked where it enters the browser: the server's answer
 * (hooks/use-menu.ts) and the copy kept on the device (lib/menu/keep.ts). Anything that is not an
 * `automatos-menu/v1` document of the right shape is refused whole (null), never half drawn.
 *
 * An entry's href is held to the theme SDK's own rules (lib/theme-sdk/internal/href.ts): a path
 * inside the app, or https out of it when the entry says it is external. So no served or kept
 * value can put another scheme into a sidebar link.
 */
import { isExternalHref, isInternalHref } from '@/lib/theme-sdk/internal/href'

import { MENU_SCHEMA, type MenuDocument, type MenuEntry, type MenuModule, type MenuSection } from './types'

type Fields = Readonly<Record<string, unknown>>

function isRecord(value: unknown): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isString(value: unknown): value is string {
  return typeof value === 'string'
}

function isNonEmptyString(value: unknown): value is string {
  return isString(value) && value.length > 0
}

function isStringOrNull(value: unknown): value is string | null {
  return value === null || isString(value)
}

/** Every item parsed, or null when the value is not an array or any item is refused. */
function parseAll<T>(value: unknown, parse: (item: unknown) => T | null): readonly T[] | null {
  if (!Array.isArray(value)) return null
  const parsed = value.map(parse)
  return parsed.every((item): item is T => item !== null) ? Object.freeze(parsed) : null
}

function parseMatch(value: unknown): readonly string[] | null {
  return parseAll(value, (prefix) => (isInternalHref(prefix) ? prefix : null))
}

function hasSafeHref(fields: Fields): boolean {
  return fields.external === true ? isExternalHref(fields.href) : isInternalHref(fields.href)
}

function hasEntryFields(fields: Fields): boolean {
  return isNonEmptyString(fields.id)
    && isString(fields.label)
    && isString(fields.short_label)
    && isStringOrNull(fields.description)
    && isString(fields.icon)
    && isStringOrNull(fields.icon_key)
    && typeof fields.external === 'boolean'
    && hasSafeHref(fields)
}

/** One entry, or null when it is the wrong shape or links anywhere unsafe. */
export function parseMenuEntry(value: unknown): MenuEntry | null {
  if (!isRecord(value) || !hasEntryFields(value)) return null
  const match = parseMatch(value.match)
  if (match === null) return null
  return Object.freeze({
    id: value.id as string,
    label: value.label as string,
    short_label: value.short_label as string,
    description: value.description as string | null,
    href: value.href as string,
    icon: value.icon as string,
    icon_key: value.icon_key as string | null,
    external: value.external as boolean,
    match,
  })
}

/** A section's module: null for core's own section, undefined when the value is refused. */
function parseModule(value: unknown): MenuModule | null | undefined {
  if (value === null) return null
  if (!isRecord(value)) return undefined
  const { id, name, version, read_only: readOnly } = value
  if (!isNonEmptyString(id) || !isString(name) || !isString(version) || typeof readOnly !== 'boolean') return undefined
  return Object.freeze({ id, name, version, read_only: readOnly })
}

function parseSection(value: unknown): MenuSection | null {
  if (!isRecord(value) || !isNonEmptyString(value.id) || !isString(value.label)) return null
  const owner = parseModule(value.module)
  const entries = parseAll(value.entries, parseMenuEntry)
  if (owner === undefined || entries === null) return null
  return Object.freeze({ id: value.id, label: value.label, module: owner, entries })
}

/** The menu document, or null for anything that is not an `automatos-menu/v1` document. */
export function parseMenuDocument(value: unknown): MenuDocument | null {
  if (!isRecord(value) || value.schema !== MENU_SCHEMA) return null
  const sections = parseAll(value.sections, parseSection)
  const footer = parseAll(value.footer, parseMenuEntry)
  if (sections === null || footer === null) return null
  return Object.freeze({ schema: MENU_SCHEMA, sections, footer })
}
