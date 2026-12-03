/**
 * PRD-288 §11.3 and §11.4 — the small checks every reader in ./parse.ts and ./parse-document.ts builds on,
 * in the style of lib/menu/parse.ts: a value of the wrong shape reads as null, and a list with one item
 * refused is refused whole.
 */

export type Fields = Readonly<Record<string, unknown>>

export function isRecord(value: unknown): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function isString(value: unknown): value is string {
  return typeof value === 'string'
}

export function isNonEmptyString(value: unknown): value is string {
  return isString(value) && value.length > 0
}

export function isStringOrNull(value: unknown): value is string | null {
  return value === null || isString(value)
}

export function isBoolean(value: unknown): value is boolean {
  return typeof value === 'boolean'
}

export function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

/** A string of `min` to `max` characters, counted as code points as the server counts them (not UTF-16 units). */
export function isText(value: unknown, min: number, max: number): value is string {
  if (!isString(value)) return false
  const length = [...value].length
  return length >= min && length <= max
}

/** Every item parsed, or null when the value is not an array or any item is refused. */
export function parseAll<T>(value: unknown, parse: (item: unknown) => T | null): readonly T[] | null {
  if (!Array.isArray(value)) return null
  const parsed = value.map(parse)
  return parsed.every((item): item is T => item !== null) ? Object.freeze(parsed) : null
}

/** A list of strings of `min` to `max` items, each non-empty; null otherwise. */
export function parseNames(value: unknown, min: number, max: number): readonly string[] | null {
  const names = parseAll(value, (item) => (isNonEmptyString(item) ? item : null))
  if (names === null || names.length < min || names.length > max) return null
  return names
}

/** True when `fields` has no key outside `allowed`. */
export function hasOnlyKeys(fields: Fields, allowed: ReadonlySet<string>): boolean {
  return Object.keys(fields).every((key) => allowed.has(key))
}
