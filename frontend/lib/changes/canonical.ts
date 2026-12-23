/**
 * PRD-316 §4.3 — the one text a document turns into, wherever it is worked out.
 *
 * The Executor (Python), core (`orchestrator/services/changes/canonical.py`) and this file must turn the same
 * document into the same bytes, because an approval is bound to their SHA-256. So the form is narrow: objects,
 * arrays, text, whole numbers, true, false and null; keys sorted; no spaces; UTF-8. The three are tested against
 * one file of examples (`orchestrator/tests/fixtures/signed_approvals/examples.json`).
 *
 * `readCanonical` reads a text the server sent and refuses one that is not exactly its own canonical form. A
 * repeated field, a decimal or a rounded number would change the text, so none of them can hide what is signed.
 */

export type Json = null | boolean | number | string | readonly Json[] | JsonObject
export interface JsonObject { readonly [name: string]: Json }

const MAX_BYTES = 1_000_000
const MAX_DEPTH = 16
const ASCII = /^[\x00-\x7f]*$/
const HALF_A_PAIR = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/

/** The value has no canonical form, or the text is not in it. */
export class CanonicalError extends Error {}

export function isObject(value: Json | undefined): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function utf8(text: string): Uint8Array {
  return new TextEncoder().encode(text)
}

function quoted(text: string): string {
  if (HALF_A_PAIR.test(text)) throw new CanonicalError('The document holds text that is not valid Unicode.')
  return JSON.stringify(text)
}

function fields(value: JsonObject, depth: number): string {
  const names = Object.keys(value)
  if (!names.every((name) => ASCII.test(name))) throw new CanonicalError('A field name must be plain ASCII text.')
  return `{${[...names].sort().map((name) => `${quoted(name)}:${write(value[name], depth + 1)}`).join(',')}}`
}

function write(value: Json, depth: number): string {
  if (depth > MAX_DEPTH) throw new CanonicalError(`The document is nested deeper than ${MAX_DEPTH} levels.`)
  if (value === null || typeof value === 'boolean') return String(value)
  if (typeof value === 'string') return quoted(value)
  if (typeof value === 'number') {
    if (!Number.isSafeInteger(value)) throw new CanonicalError('A number must be whole and at most 2^53 - 1.')
    return String(value === 0 ? 0 : value)
  }
  if (Array.isArray(value)) return `[${value.map((item: Json) => write(item, depth + 1)).join(',')}]`
  if (isObject(value)) return fields(value, depth)
  throw new CanonicalError('The document holds a value that is not JSON.')
}

/** The value as canonical JSON text. */
export function canonicalText(value: Json): string {
  const text = write(value, 0)
  if (utf8(text).length > MAX_BYTES) throw new CanonicalError(`The document is larger than ${MAX_BYTES} bytes.`)
  return text
}

/** The value `text` holds, when `text` is exactly its canonical form. */
export function readCanonical(text: string): Json {
  let value: Json
  try {
    value = JSON.parse(text) as Json
  } catch {
    throw new CanonicalError('The document is not valid JSON.')
  }
  if (canonicalText(value) !== text) throw new CanonicalError('The document is not in its canonical form.')
  return value
}

export async function sha256(bytes: Uint8Array): Promise<Uint8Array> {
  return new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
}

/** What a hash of this kind of document covers: its kind, a line end, then its canonical text. */
export function domainBytes(kind: string, value: Json): Uint8Array {
  return utf8(`${kind}\n${canonicalText(value)}`)
}

/** `sha256:` and the hex digest over the kind of document and its canonical text. */
export async function domainHash(kind: string, value: Json): Promise<string> {
  const digest = await sha256(domainBytes(kind, value))
  return `sha256:${Array.from(digest, (byte) => byte.toString(16).padStart(2, '0')).join('')}`
}
