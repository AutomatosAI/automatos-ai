/**
 * PRD-288 §11.3 and §11.6 — what the API client's module records and page methods need around the
 * request itself: the query strings they append after their literal paths, and the reading of an answer
 * (a parser from ./parse.ts that answers null becomes one plain sentence, thrown as a plain Error, as
 * lib/modules/rows.ts does).
 */
import { DOCUMENT_REFUSED, UNSAFE_PATH_SEGMENT } from './labels'
import type { RecordsQuery, Where } from './types'

const WHERE_PREFIX = 'where.'
/** Values that are no segment at all, or that a browser collapses into another route. */
const NOT_A_SEGMENT: ReadonlySet<string> = new Set(['', '.', '..'])

/**
 * One segment of an API path: `value` encoded, or a plain Error for '', '.' and '..'. encodeURIComponent
 * leaves dots alone, and the browser collapses a dot segment, so `..` would send the request elsewhere.
 */
export function pathSegment(value: string): string {
  if (NOT_A_SEGMENT.has(value)) throw new Error(UNSAFE_PATH_SEGMENT)
  return encodeURIComponent(value)
}

/** `parse(value)`, or a plain Error carrying `sentence` when the answer is not of its shape. */
export function readAnswer<T>(value: unknown, parse: (answer: unknown) => T | null, sentence: string): T {
  const parsed = parse(value)
  if (parsed === null) throw new Error(sentence)
  return parsed
}

/** True for the error a page answer the browser could not read is thrown as: a retry cannot help it. */
export function isRefusedDocument(error: unknown): boolean {
  return error instanceof Error && error.message === DOCUMENT_REFUSED && !('status' in error)
}

function search(entries: readonly (readonly [string, string])[]): string {
  if (entries.length === 0) return ''
  return `?${new URLSearchParams(entries.map(([key, value]) => [key, value])).toString()}`
}

function whereEntries(where: Where | undefined): (readonly [string, string])[] {
  return Object.entries(where ?? {}).map(([field, value]) => [`${WHERE_PREFIX}${field}`, String(value)] as const)
}

/** `?where.<field>=<value>&…`, or '' with no filter (§11.3). */
export function whereSearch(where?: Where): string {
  return search(whereEntries(where))
}

/** `?limit=…&cursor=…&sort=…&order=…&where.<field>=…`, with only what the query sets, or ''. */
export function recordsSearch(query?: RecordsQuery): string {
  if (query === undefined) return ''
  const plain: (readonly [string, string])[] = [
    ['limit', query.limit === undefined ? '' : String(query.limit)],
    ['cursor', query.cursor ?? ''],
    ['sort', query.sort ?? ''],
    ['order', query.order ?? ''],
  ]
  return search([...plain.filter(([, value]) => value !== ''), ...whereEntries(query.where)])
}
