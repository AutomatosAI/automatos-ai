/**
 * PRD-288 §10.4 — how the registry of built-in pages (./built-in-pages.ts) builds its map.
 *
 * The generated registry imports each `frontend/ee/<folder>/pages.ts` and hands them here. Each
 * exports `MODULE_ID` (`<namespace>.<slug>`) and `PAGES`, a record from page id to the screen's
 * lazy import. Every id is held to its grammar (§9.1, §10.4) before it becomes a key, and two
 * folders naming one module are refused, as two packages with one `MODULE_ID` are on the server
 * (§10.1). A refusal names what broke the rule, so a build that ships a bad pages file fails as it
 * loads the registry, never half loaded.
 *
 * With no built-in code (the committed registry) it is handed nothing and answers an empty map.
 */
import type { ComponentType } from 'react'

/** A built-in screen's lazy import: the module whose default export is the screen. */
export type BuiltInScreenLoader = () => Promise<{ readonly default: ComponentType }>

/** What one `frontend/ee/<folder>/pages.ts` exports. */
export interface BuiltInPagesSource {
  readonly MODULE_ID: string
  readonly PAGES: Readonly<Record<string, BuiltInScreenLoader>>
}

/** §9.1: a lower-case letter, then up to 19 letters or digits. */
const NAMESPACE = '[a-z][a-z0-9]{0,19}'
/** §9.1: a lower-case letter, then up to 29 letters, digits or hyphens, not ending in a hyphen and never two hyphens in a row. */
const SLUG = '(?![a-z0-9-]*--)[a-z](?:[a-z0-9-]{0,28}[a-z0-9])?'
export const MODULE_ID_PATTERN = new RegExp(`^${NAMESPACE}\\.${SLUG}$`)
/** §10.4: a lower-case letter, then up to 31 letters, digits or hyphens. */
export const PAGE_ID_PATTERN = /^[a-z][a-z0-9-]{0,31}$/

/** The key a page is registered under: `<module id>/<page id>`. */
export function builtInPageKey(moduleId: string, pageId: string): string {
  return `${moduleId}/${pageId}`
}

function refuse(what: string): never {
  throw new Error(`Built-in pages: ${what}`)
}

/** One source's pages as `[key, loader]`, each id and loader checked first. */
function pagesOf(source: BuiltInPagesSource): Array<readonly [string, BuiltInScreenLoader]> {
  const moduleId = source.MODULE_ID
  if (typeof moduleId !== 'string' || !MODULE_ID_PATTERN.test(moduleId)) {
    refuse(`the module id ${JSON.stringify(moduleId)} is not <namespace>.<slug>.`)
  }
  const pages = source.PAGES
  if (typeof pages !== 'object' || pages === null) refuse(`${moduleId} exports no PAGES record.`)
  return Object.keys(pages).map((pageId) => {
    if (!PAGE_ID_PATTERN.test(pageId)) refuse(`${moduleId} names the page id ${JSON.stringify(pageId)}, outside ${PAGE_ID_PATTERN}.`)
    const load = pages[pageId]
    if (typeof load !== 'function') refuse(`${moduleId}/${pageId} is not a lazy import.`)
    return [builtInPageKey(moduleId, pageId), load] as const
  })
}

/** The first value `values` holds twice, or undefined. */
function firstRepeated(values: readonly string[]): string | undefined {
  return values.find((value, index) => values.indexOf(value) !== index)
}

/** Every page of every source, by `<module id>/<page id>`. Throws on a bad id or a module named twice. */
export function builtInPageMap(sources: readonly BuiltInPagesSource[]): ReadonlyMap<string, BuiltInScreenLoader> {
  const entries = sources.flatMap(pagesOf)
  const twice = firstRepeated(sources.map((source) => source.MODULE_ID))
  if (twice !== undefined) refuse(`two pages files name the module ${twice}.`)
  return new Map(entries)
}
