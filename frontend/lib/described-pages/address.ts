/**
 * PRD-288 §11.4 — the addresses a described page links to.
 *
 * `open`, `create` and `then` name a page of the same module by its id; its address is the `href` the
 * module's row gives that page. The record an address names is `?record=<id>` on the page's own address,
 * and only a UUID is read from it.
 * Pure functions: the row's pages in, an address out.
 */
import { modulePagesOf } from '@/lib/modules/module-pages'
import type { ModulePartPage, ModuleRow } from '@/lib/modules/types'

/** The query-string name of the record an address names. */
export const RECORD_PARAM = 'record'

/** Every page of the row's parts that are in (built-in and described), by id. */
export function pagesById(row: Pick<ModuleRow, 'parts'>): ReadonlyMap<string, ModulePartPage> {
  return new Map(modulePagesOf(row).map(({ page }) => [page.id, page]))
}

/** The address of the page `pageId`, naming `recordId` when one is given; null for a page the row lacks. */
export function pageHref(
  pages: ReadonlyMap<string, ModulePartPage>,
  pageId: string,
  recordId?: string | null,
): string | null {
  const page = pages.get(pageId)
  if (page === undefined) return null
  if (!recordId) return page.href
  return `${page.href}?${new URLSearchParams([[RECORD_PARAM, recordId]]).toString()}`
}

/**
 * The address of a detail page for record type `typeName` showing `recordId`, or null when the module
 * declares no page matching that type (by page id first, then by page path).
 */
export function recordDetailHref(
  pages: ReadonlyMap<string, ModulePartPage>,
  typeName: string,
  recordId: string,
): string | null {
  const byId = pages.get(typeName)
  if (byId !== undefined) return pageHref(pages, byId.id, recordId)
  for (const page of pages.values()) {
    if (page.path === typeName) return pageHref(pages, page.id, recordId)
  }
  return null
}

/** A record's id: a UUID in its usual 8-4-4-4-12 hex form, any case. */
const RECORD_ID_GRAMMAR = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

/**
 * The record the address names, or null when it names none. Anyone can type an address, and the id becomes
 * a segment of an API path, so only a UUID is taken: anything else reads as an address that names no record.
 */
export function recordIdOf(params: Pick<URLSearchParams, 'get'> | null | undefined): string | null {
  const value = params?.get(RECORD_PARAM) ?? null
  return value !== null && RECORD_ID_GRAMMAR.test(value) ? value : null
}
